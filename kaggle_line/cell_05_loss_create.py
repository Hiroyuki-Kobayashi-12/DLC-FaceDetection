# Cell 5 Loss Create
# ============================================================
#
# このセルの役割:
#
#   Configで選択されたモデルに対応するLossを作成します。
#   モデル出力の解釈、target変換、Loss計算は、
#   モデル専用のLossクラス内へ閉じ込めます。
#
# 現在実装しているLoss:
#
#   - YOLOv5Loss
#
# Lossの内訳（YOLOv5は3つのLossの合計で学習します）:
#
#   Box Loss:
#     予測bboxと正解bboxのずれです。CIoUという指標で測ります。
#     重なり具合だけでなく、中心の距離と縦横比の違いも罰します。
#
#   Objectness Loss:
#     「その場所に顔があるか」の予測のずれです。
#     全グリッド・全アンカーに対して計算します。
#     正解の場所では、予測bboxと正解bboxのIoUを
#     そのまま正解値として使う点がYOLOv5の特徴です。
#
#   Classification Loss:
#     「何のクラスか」の予測のずれです。
#     顔検出は1クラスだけのため、この実装では計算されず0になります。
#     顔かどうかはObjectnessが担います。
#
# 計算の流れ:
#
#   1. target変換:
#      Datasetのtarget（xyxyピクセル座標）を、
#      [image, class, x, y, w, h] の正規化座標へ変換します。
#   2. アンカー割当:
#      正解bboxごとに、大きさの合うアンカーと
#      担当するグリッドセルを決めます。
#   3. 層ごとの計算:
#      3つの検出層（80x80 / 40x40 / 20x20）それぞれで
#      Box / Objectness / Classification Lossを計算し、合計します。
#
# 設計ルール:
#
#   - モデルごとに独立したLossクラスを作る
#   - 共通親クラスと共通Loss計算関数は作らない
#   - Train / Validationへモデル固有処理を漏らさない
#   - __call__()の入力形式と返り値形式だけを統一する
#   - 例外処理と確認用printは置かない
#
# Configから受け取る定数:
#
#   YOLOV5_BOX_LOSS_WEIGHT
#   YOLOV5_OBJECTNESS_LOSS_WEIGHT
#   YOLOV5_CLASSIFICATION_LOSS_WEIGHT
#   YOLOV5_OBJECTNESS_POSITIVE_WEIGHT
#   YOLOV5_CLASSIFICATION_POSITIVE_WEIGHT
#   YOLOV5_ANCHOR_MATCH_THRESHOLD
#   YOLOV5_LABEL_SMOOTHING
#   YOLOV5_FOCAL_GAMMA
#   YOLOV5_FOCAL_ALPHA
#   YOLOV5_OBJECTNESS_IOU_RATIO
#   YOLOV5_OBJECTNESS_BALANCE
#
# 前のセルから受け取る変数:
#
#   model
#   MODEL_METADATA
#
# 後続セルへ渡す変数:
#
#   criterion
#   LOSS_METADATA
#
# criterionの統一入力:
#
#   criterion(
#       model_output=model_output,
#       targets=targets,
#       image_height=image_height,
#       image_width=image_width,
#   )
#
# criterionの統一返り値:
#
#   {
#       "loss": backwardに使用する合計Loss,
#       "box_loss": 記録用Box Loss,
#       "objectness_loss": 記録用Objectness Loss,
#       "classification_loss": 記録用Classification Loss,
#   }
#
# Cell 3のtarget["levels"]は維持しますが、
# このセルでは難易度によるbbox選択を行いません。
#
# ============================================================


import math

import torch
import torch.nn as nn


# ============================================================
# YOLOv5 Loss
# ============================================================

class YOLOv5Loss:
    """アンカーありYOLOv5のLossを計算する専用クラスです。"""

    def __init__(self, model):
        """モデル、Config、Detect Head情報を保持します。"""
        self.model = model
        self.device = next(model.parameters()).device

        # Detect Headはモデルの最終層です。
        # クラス数・アンカー数・検出層数・アンカーの大きさは
        # モデル構造に依存するため、Configではなくここから取得します。
        self.detect = model.model[-1]

        self.loss_name = "yolov5_custom_loss"
        self.model_family = "yolov5"
        self.loss_components = (
            "loss",
            "box_loss",
            "objectness_loss",
            "classification_loss",
        )

        # Configから取得するYOLOv5専用Loss設定です。
        self.box_weight = YOLOV5_BOX_LOSS_WEIGHT
        self.objectness_weight = YOLOV5_OBJECTNESS_LOSS_WEIGHT
        self.classification_weight = YOLOV5_CLASSIFICATION_LOSS_WEIGHT
        self.objectness_positive_weight = YOLOV5_OBJECTNESS_POSITIVE_WEIGHT
        self.classification_positive_weight = YOLOV5_CLASSIFICATION_POSITIVE_WEIGHT
        self.anchor_match_threshold = YOLOV5_ANCHOR_MATCH_THRESHOLD
        self.label_smoothing = YOLOV5_LABEL_SMOOTHING
        self.focal_gamma = YOLOV5_FOCAL_GAMMA
        self.focal_alpha = YOLOV5_FOCAL_ALPHA
        self.objectness_iou_ratio = YOLOV5_OBJECTNESS_IOU_RATIO
        self.objectness_balance = YOLOV5_OBJECTNESS_BALANCE

        # Detect Headからモデル構造に依存する値を取得します。
        self.num_classes = self.detect.nc
        self.num_anchors = self.detect.na
        self.num_detection_layers = self.detect.nl
        self.anchors = self.detect.anchors

        # Label Smoothing用の正解値です。
        # 正解を1.0ちょうどにせず少し緩めることで、
        # モデルが過度に自信を持つことを抑えます。
        # label_smoothingが0.0の場合は通常どおり1.0と0.0になります。
        self.class_positive_target = 1.0 - 0.5 * self.label_smoothing
        self.class_negative_target = 0.5 * self.label_smoothing

        self.objectness_bce = None
        self.classification_bce = None

    def yolov5_bce_losses(self):
        """ObjectnessとClassificationのBCEを作成します。

        BCE（Binary Cross Entropy）は「ある/ない」の
        2値予測に対するLossです。
        reduction="none"として要素ごとのLossをそのまま返し、
        平均化はFocal Lossの係数を掛けた後に行います。
        pos_weightは、正例（顔がある場所）のLossを
        何倍に重く見るかの設定です。
        正例は負例より圧倒的に少ないため、調整の余地があります。
        """
        self.objectness_bce = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(
                [self.objectness_positive_weight],
                device=self.device,
            ),
            reduction="none",
        )

        self.classification_bce = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(
                [self.classification_positive_weight],
                device=self.device,
            ),
            reduction="none",
        )

    def yolov5_focal_loss(self, loss, prediction, target):
        """Configで有効な場合、BCEへFocal Loss係数を適用します。

        Focal Lossは、すでに正しく予測できている簡単な例の
        Lossを小さくし、難しい例に学習を集中させる仕組みです。
        focal_gammaが0.0の場合は通常のBCEの平均を返します。
        """
        if self.focal_gamma == 0.0:
            return loss.mean()

        probability = torch.sigmoid(prediction)

        # 正解方向の予測確率です。
        # 正例ではprobability、負例では1-probabilityが
        # 「正しく予測できている度合い」になります。
        predicted_probability = (
            target * probability
            + (1.0 - target) * (1.0 - probability)
        )

        # 正例と負例の重み付けです。
        alpha_factor = (
            target * self.focal_alpha
            + (1.0 - target) * (1.0 - self.focal_alpha)
        )

        # 正しく予測できている例ほど小さくなる係数です。
        # focal_gammaが大きいほど、簡単な例を強く割り引きます。
        modulating_factor = (
            1.0 - predicted_probability
        ).pow(self.focal_gamma)

        return (
            loss
            * alpha_factor
            * modulating_factor
        ).mean()

    def yolov5_objectness_loss(self, prediction, target):
        """Objectness BCEまたはFocal Lossを計算します。"""
        loss = self.objectness_bce(
            prediction,
            target,
        )

        return self.yolov5_focal_loss(
            loss=loss,
            prediction=prediction,
            target=target,
        )

    def yolov5_classification_loss(self, prediction, target):
        """Classification BCEまたはFocal Lossを計算します。"""
        loss = self.classification_bce(
            prediction,
            target,
        )

        return self.yolov5_focal_loss(
            loss=loss,
            prediction=prediction,
            target=target,
        )

    def yolov5_xyxy_to_xywh(
        self,
        boxes,
        image_height,
        image_width,
    ):
        """リサイズ後xyxyを0から1の中心座標xywhへ変換します。

        YOLOv5はbboxを「中心座標と大きさ」で扱い、
        座標は画像サイズで割った0から1の値にそろえます。
        こうすることで、入力サイズが変わっても
        同じ計算式を使えるようになります。
        """
        normalized_boxes = torch.zeros_like(boxes)

        normalized_boxes[:, 0] = (
            (boxes[:, 0] + boxes[:, 2])
            / 2.0
            / float(image_width)
        )

        normalized_boxes[:, 1] = (
            (boxes[:, 1] + boxes[:, 3])
            / 2.0
            / float(image_height)
        )

        normalized_boxes[:, 2] = (
            (boxes[:, 2] - boxes[:, 0])
            / float(image_width)
        )

        normalized_boxes[:, 3] = (
            (boxes[:, 3] - boxes[:, 1])
            / float(image_height)
        )

        return normalized_boxes.clamp(0.0, 1.0)

    def yolov5_image_targets(
        self,
        target,
        image_index,
        image_height,
        image_width,
    ):
        """画像1枚分のtargetを[image, class, x, y, w, h]へ変換します。

        imageはバッチ内の何枚目か、classはクラスID、
        x, y, w, hは正規化した中心座標と大きさです。
        バッチ全体の顔を1つの表にまとめるための形式です。
        """
        boxes = target["boxes"].to(self.device)
        labels = target["labels"].to(self.device)

        if boxes.shape[0] == 0:
            return torch.zeros(
                (0, 6),
                dtype=torch.float32,
                device=self.device,
            )

        normalized_boxes = self.yolov5_xyxy_to_xywh(
            boxes=boxes,
            image_height=image_height,
            image_width=image_width,
        )

        image_indices = torch.full(
            (boxes.shape[0], 1),
            float(image_index),
            dtype=torch.float32,
            device=self.device,
        )

        class_ids = labels.float().unsqueeze(1)

        return torch.cat(
            [image_indices, class_ids, normalized_boxes],
            dim=1,
        )

    def yolov5_batch_targets(
        self,
        targets,
        image_height,
        image_width,
    ):
        """バッチ内の全targetを[M, 6]形式へまとめます。"""
        batch_targets = []

        for image_index, target in enumerate(targets):
            image_targets = self.yolov5_image_targets(
                target=target,
                image_index=image_index,
                image_height=image_height,
                image_width=image_width,
            )

            if image_targets.shape[0] > 0:
                batch_targets.append(image_targets)

        if len(batch_targets) == 0:
            return torch.zeros(
                (0, 6),
                dtype=torch.float32,
                device=self.device,
            )

        return torch.cat(batch_targets, dim=0)

    def yolov5_anchor_targets(self, predictions, targets):
        """正解bboxを各検出層のアンカーとグリッドへ割り当てます。

        YOLOv5の各グリッドセルは、大きさの異なるアンカーを
        複数持っています。正解bboxごとに、
        「どの検出層の、どのアンカーが、どのセルで担当するか」
        を決めるのがこの処理です。担当が決まった予測だけが
        Box Lossの対象になり、それ以外はObjectnessの負例になります。

        割り当ての条件は2つです。

          1. アンカーとの大きさの比がしきい値未満であること
             大きさがかけ離れたアンカーには担当させません。
          2. bbox中心がセルの端に近い場合は、隣のセルも担当に加える
             中心が境界付近にある顔を取りこぼさないためです。

        返り値は検出層ごとのリストで、
        クラス・正解bbox・担当位置のindex・アンカーの大きさです。
        """
        target_classes = []
        target_boxes = []
        target_indices = []
        target_anchors = []

        num_targets = targets.shape[0]

        # 正規化座標（0から1）をグリッド座標へ変換する倍率です。
        # [image, class, x, y, w, h, anchor] の7要素に対応し、
        # x, y, w, h の部分だけを層ごとに書き換えます。
        gain = torch.ones(
            7,
            device=self.device,
        )

        # 全ての正解bboxを、全アンカー分に複製します。
        # 「どのアンカーが担当できるか」は後で絞り込むため、
        # まず全組み合わせを作ってから条件で選別します。
        # 末尾の列にはアンカー番号を持たせます。
        anchor_indices = torch.arange(
            self.num_anchors,
            device=self.device,
        ).float().view(
            self.num_anchors,
            1,
        ).repeat(
            1,
            num_targets,
        )

        expanded_targets = torch.cat(
            [
                targets.repeat(self.num_anchors, 1, 1),
                anchor_indices[..., None],
            ],
            dim=2,
        )

        # bbox中心がセルの端からこの割合以内にある場合、
        # 隣のセルも担当に加えます。
        offset_scale = 0.5

        offset_directions = torch.tensor(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [-1.0, 0.0],
                [0.0, -1.0],
            ],
            device=self.device,
        ) * offset_scale

        # 検出層（80x80 / 40x40 / 20x20）ごとに割り当てます。
        # 層ごとにグリッドの細かさとアンカーの大きさが異なります。
        for layer_index, prediction in enumerate(predictions):
            anchors = self.anchors[layer_index]

            # 正規化座標をこの層のグリッド座標へ変換します。
            # 例: x=0.5 は、80x80の層では40.0になります。
            gain[2:6] = torch.tensor(
                [
                    prediction.shape[3],
                    prediction.shape[2],
                    prediction.shape[3],
                    prediction.shape[2],
                ],
                device=self.device,
            )

            layer_targets = expanded_targets * gain

            if num_targets > 0:
                # 正解bboxとアンカーの大きさの比を求めます。
                # 幅・高さの両方で、大きい方/小さい方の比が
                # しきい値未満のアンカーだけを担当候補に残します。
                width_height_ratio = (
                    layer_targets[..., 4:6]
                    / anchors[:, None]
                )

                anchor_mask = torch.max(
                    width_height_ratio,
                    1.0 / width_height_ratio,
                ).amax(dim=2) < self.anchor_match_threshold

                layer_targets = layer_targets[anchor_mask]

                # bbox中心がセルの端に近いかどうかを判定します。
                # grid_xyの小数部分が中心のセル内位置を表します。
                grid_xy = layer_targets[:, 2:4]
                inverse_grid_xy = gain[[2, 3]] - grid_xy

                near_left, near_top = (
                    (grid_xy % 1.0 < offset_scale)
                    & (grid_xy > 1.0)
                ).T

                near_right, near_bottom = (
                    (inverse_grid_xy % 1.0 < offset_scale)
                    & (inverse_grid_xy > 1.0)
                ).T

                # 担当セルの候補は「中心のセル＋上下左右の隣」です。
                # 中心のセルは常に対象とし、隣のセルは
                # 中心がその方向の端に近い場合だけ対象にします。
                offset_mask = torch.stack(
                    [
                        torch.ones_like(near_left),
                        near_left,
                        near_top,
                        near_right,
                        near_bottom,
                    ]
                )

                layer_targets = layer_targets.repeat(
                    (5, 1, 1)
                )[offset_mask]

                offsets = (
                    torch.zeros_like(grid_xy)[None]
                    + offset_directions[:, None]
                )[offset_mask]
            else:
                layer_targets = expanded_targets[0]
                offsets = 0

            image_indices, class_ids = layer_targets[:, :2].long().T
            grid_xy = layer_targets[:, 2:4]
            grid_wh = layer_targets[:, 4:6]
            anchor_ids = layer_targets[:, 6].long()

            # 担当セルの座標を求めます。
            # offsetsは隣のセルを担当する場合のずれです。
            grid_indices = (grid_xy - offsets).long()
            grid_x, grid_y = grid_indices.T

            # 画像の端ではグリッドの外を指すことがあるため、
            # 有効範囲内へ収めます。
            grid_x = grid_x.clamp(0, prediction.shape[3] - 1)
            grid_y = grid_y.clamp(0, prediction.shape[2] - 1)

            target_indices.append(
                (
                    image_indices,
                    anchor_ids,
                    grid_y,
                    grid_x,
                )
            )

            # 正解bboxは「担当セル内の相対位置＋大きさ」で保持します。
            # 予測側も同じ形式にデコードしてから比較します。
            target_boxes.append(
                torch.cat(
                    [grid_xy - grid_indices, grid_wh],
                    dim=1,
                )
            )

            target_anchors.append(
                anchors[anchor_ids]
            )

            target_classes.append(class_ids)

        return (
            target_classes,
            target_boxes,
            target_indices,
            target_anchors,
        )

    def yolov5_ciou(self, predicted_boxes, target_boxes):
        """中心座標xywh同士のComplete IoUを計算します。

        CIoUは、通常のIoU（重なり具合）に
        2つの罰則を加えた指標です。

          CIoU = IoU
                 - 中心間距離の罰則
                 - 縦横比の違いの罰則

        重なっていないbbox同士でも、中心が近いほど
        高い値になるため、学習の手がかりが得られます。
        Box Lossは (1 - CIoU) として使います。
        """
        predicted_xy = predicted_boxes[:, :2]
        predicted_wh = predicted_boxes[:, 2:4].clamp(min=1e-7)
        target_xy = target_boxes[:, :2]
        target_wh = target_boxes[:, 2:4].clamp(min=1e-7)

        predicted_half_wh = predicted_wh / 2.0
        target_half_wh = target_wh / 2.0

        predicted_top_left = predicted_xy - predicted_half_wh
        predicted_bottom_right = predicted_xy + predicted_half_wh
        target_top_left = target_xy - target_half_wh
        target_bottom_right = target_xy + target_half_wh

        intersection_top_left = torch.maximum(
            predicted_top_left,
            target_top_left,
        )
        intersection_bottom_right = torch.minimum(
            predicted_bottom_right,
            target_bottom_right,
        )

        intersection_wh = (
            intersection_bottom_right
            - intersection_top_left
        ).clamp(min=0.0)

        intersection_area = (
            intersection_wh[:, 0]
            * intersection_wh[:, 1]
        )

        predicted_area = predicted_wh[:, 0] * predicted_wh[:, 1]
        target_area = target_wh[:, 0] * target_wh[:, 1]
        union_area = predicted_area + target_area - intersection_area

        # IoU = 重なった面積 / 合わせた面積 です。
        iou = intersection_area / union_area.clamp(min=1e-7)

        # 中心同士の距離の2乗です。
        # 後で「2つのbboxを囲む最小の矩形の対角線」で割り、
        # 大きさに依存しない割合へ変換します。
        center_distance = (
            (predicted_xy - target_xy).pow(2).sum(dim=1)
        )

        enclosing_top_left = torch.minimum(
            predicted_top_left,
            target_top_left,
        )
        enclosing_bottom_right = torch.maximum(
            predicted_bottom_right,
            target_bottom_right,
        )
        enclosing_diagonal = (
            (enclosing_bottom_right - enclosing_top_left)
            .pow(2)
            .sum(dim=1)
            .clamp(min=1e-7)
        )

        # 縦横比の違いを、角度の差として測ります。
        aspect_ratio_difference = (
            4.0
            / math.pi**2
            * (
                torch.atan(target_wh[:, 0] / target_wh[:, 1])
                - torch.atan(predicted_wh[:, 0] / predicted_wh[:, 1])
            ).pow(2)
        )

        # 縦横比の罰則の重みです。
        # IoUが低い間は重みを小さくし、まず重なりと中心を
        # 合わせることを優先します。
        # 重み自体は勾配計算の対象にしません。
        with torch.no_grad():
            aspect_ratio_weight = (
                aspect_ratio_difference
                / (1.0 - iou + aspect_ratio_difference).clamp(min=1e-7)
            )

        return (
            iou
            - center_distance / enclosing_diagonal
            - aspect_ratio_weight * aspect_ratio_difference
        )

    def yolov5_loss(self, predictions, targets):
        """Box、Objectness、Classification Lossを計算します。

        検出層ごとに次を行い、3層分を合計します。

          1. 担当が決まった予測をbboxへデコードし、CIoUでBox Loss
          2. Objectnessの正解値を作り、全セルでObjectness Loss
          3. クラスが複数ある場合だけClassification Loss
        """
        box_loss = torch.zeros(1, device=self.device)
        objectness_loss = torch.zeros(1, device=self.device)
        classification_loss = torch.zeros(1, device=self.device)

        (
            target_classes,
            target_boxes,
            target_indices,
            target_anchors,
        ) = self.yolov5_anchor_targets(
            predictions=predictions,
            targets=targets,
        )

        for layer_index, prediction in enumerate(predictions):
            image_indices, anchor_ids, grid_y, grid_x = target_indices[
                layer_index
            ]

            # Objectnessの正解値は、まず全て0（顔なし）で作り、
            # 担当が決まった場所だけ後で書き換えます。
            objectness_targets = torch.zeros(
                prediction.shape[:4],
                dtype=prediction.dtype,
                device=self.device,
            )

            num_layer_targets = image_indices.shape[0]

            if num_layer_targets > 0:
                # 担当が決まった予測だけを取り出します。
                matched_predictions = prediction[
                    image_indices,
                    anchor_ids,
                    grid_y,
                    grid_x,
                ]

                # モデルの生出力をbboxへデコードします。
                # 中心位置は sigmoid*2-0.5 で、担当セルを中心に
                # -0.5から1.5の範囲を動けるようにします。
                # 隣のセルを担当する場合に、中心がセル外へ
                # 出られるようにするための範囲です。
                predicted_xy = (
                    matched_predictions[:, :2].sigmoid()
                    * 2.0
                    - 0.5
                )

                # 大きさは (sigmoid*2)^2 倍のアンカーサイズです。
                # アンカーの0倍から4倍まで調整できます。
                predicted_wh = (
                    matched_predictions[:, 2:4].sigmoid()
                    * 2.0
                ).pow(2) * target_anchors[layer_index]

                predicted_boxes = torch.cat(
                    [predicted_xy, predicted_wh],
                    dim=1,
                )

                ciou = self.yolov5_ciou(
                    predicted_boxes=predicted_boxes,
                    target_boxes=target_boxes[layer_index],
                )

                # CIoUが高いほどLossは小さくなります。
                box_loss += (1.0 - ciou).mean()

                # Objectnessの正解値には、予測bboxと正解bboxの
                # IoU（CIoUを0以上に切り取った値）を使います。
                # 「位置が合っている予測ほど自信を持ってよい」
                # という教え方です。
                # objectness_iou_ratioが1.0の場合はIoUそのまま、
                # 0.0の場合は正解値が常に1.0になります。
                objectness_iou = ciou.detach().clamp(min=0.0)
                objectness_targets[
                    image_indices,
                    anchor_ids,
                    grid_y,
                    grid_x,
                ] = (
                    (1.0 - self.objectness_iou_ratio)
                    + self.objectness_iou_ratio * objectness_iou
                ).to(objectness_targets.dtype)

                # クラスが1つだけの場合はClassification Lossを
                # 計算しません。顔かどうかはObjectnessが担います。
                if self.num_classes > 1:
                    class_targets = torch.full_like(
                        matched_predictions[:, 5:],
                        self.class_negative_target,
                    )

                    class_targets[
                        torch.arange(
                            num_layer_targets,
                            device=self.device,
                        ),
                        target_classes[layer_index],
                    ] = self.class_positive_target

                    classification_loss += self.yolov5_classification_loss(
                        prediction=matched_predictions[:, 5:],
                        target=class_targets,
                    )

            # Objectnessは担当の有無にかかわらず全セルで計算します。
            # 予測の5番目の要素（index 4）がObjectnessです。
            layer_objectness_loss = self.yolov5_objectness_loss(
                prediction=prediction[..., 4],
                target=objectness_targets,
            )

            # 検出層ごとに重みを変えます。
            # 細かい層（80x80）はセル数が多くLossが大きくなりやすいため、
            # Configのbalanceで層間のバランスを取ります。
            objectness_loss += (
                layer_objectness_loss
                * self.objectness_balance[layer_index]
            )

        # 3つのLossのバランスをConfigの重みで調整します。
        box_loss *= self.box_weight
        objectness_loss *= self.objectness_weight
        classification_loss *= self.classification_weight

        # 合計Lossにはバッチサイズを掛けます。
        # YOLOv5本家のComputeLossと同じ形で、
        # 学習側の勾配蓄積などの調整と組み合わせて使います。
        total_loss = (
            box_loss
            + objectness_loss
            + classification_loss
        ) * predictions[0].shape[0]

        return {
            "loss": total_loss,
            "box_loss": box_loss.detach(),
            "objectness_loss": objectness_loss.detach(),
            "classification_loss": classification_loss.detach(),
        }

    def yolov5_predictions(self, model_output):
        """学習・評価モードの出力差を吸収し、生の予測を返します。

        YOLOv5は学習モードでは生の予測だけを返し、
        評価モードでは（デコード済み予測, 生の予測）の
        タプルを返します。Loss計算には生の予測が必要です。
        """
        if self.model.training:
            return model_output

        return model_output[1]

    def __call__(
        self,
        model_output,
        targets,
        image_height,
        image_width,
    ):
        """モデル出力とtargetから1バッチ分のLossを計算します。"""
        predictions = self.yolov5_predictions(
            model_output=model_output
        )

        yolov5_targets = self.yolov5_batch_targets(
            targets=targets,
            image_height=image_height,
            image_width=image_width,
        )

        return self.yolov5_loss(
            predictions=predictions,
            targets=yolov5_targets,
        )

    def yolov5_result(self):
        """YOLOv5 Lossを全Loss共通の返り値形式へまとめます。"""
        return {
            "criterion": self,
            "loss_name": self.loss_name,
            "model_family": self.model_family,
            "loss_components": self.loss_components,
        }

    def create(self):
        """YOLOv5 Lossの部品を作成し、統一形式で返します。"""
        self.yolov5_bce_losses()

        return self.yolov5_result()


# ============================================================
# Loss Select
# ============================================================

if MODEL_METADATA["model_family"] == "yolov5":
    loss_builder = YOLOv5Loss(model=model)


# ============================================================
# Loss Create
# ============================================================

criterion_result = loss_builder.create()


# ============================================================
# Output
# ============================================================

criterion = criterion_result["criterion"]

LOSS_METADATA = {
    "loss_name": criterion_result["loss_name"],
    "model_family": criterion_result["model_family"],
    "loss_components": criterion_result["loss_components"],
}
