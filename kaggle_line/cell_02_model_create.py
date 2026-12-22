# Cell 2 Model Create
# ============================================================
#
# このセルの役割:
#
#   Configで選択されたモデルを作成し、
#   後続セルで共通して扱える形式にそろえます。
#
# モデルごとに独立したハードクラスを作成し、
# モデル固有の構築処理は、対応するクラス内へ閉じ込めます。
#
# 現在実装しているモデル:
#
#   - YOLOv5
#
# YOLOv5の構造（入力640x640の場合）:
#
#   backbone（特徴抽出）:
#     画像を段階的に小さくしながら、顔らしい特徴を集めます。
#     出力は 80x80 / 40x40 / 20x20 の3つの解像度です。
#     小さい解像度ほど受容野が広く、大きな顔の検出に向きます。
#     末尾にはSPPFがあり、異なる大きさのプーリングで
#     文脈情報を集めます。
#
#   neck（特徴融合）:
#     3つの解像度の特徴を上下に混ぜ合わせ、
#     小さい顔と大きい顔の両方に効く特徴へ整えます。
#
#   head（検出）:
#     3つの解像度それぞれで、bbox・objectness・クラスを予測します。
#
# ASPPについて:
#
#   ConfigのUSE_ASPPがTrueの場合、backbone末尾のSPPFを
#   ASPP（Atrous Spatial Pyramid Pooling）へ置き換えます。
#   ASPPはdilation（畳み込みの間引き幅）の異なる畳み込みを
#   並列に並べ、複数の受容野の特徴を同時に集めるモジュールです。
#   入力・出力チャンネル数はSPPFと同じにそろえるため、
#   neck以降の構造は変更しません。
#   SPPFの事前学習重みはASPPへ引き継げないため、
#   ASPP部分だけランダム初期化から学習します。
#
# 設計ルール:
#
#   - 共通親クラスを作らない
#   - 共通モデル生成関数を作らない
#   - モデル固有の処理をクラス外で共有しない
#   - クラス内の処理は小さな部品へ分割する
#   - create()の返り値形式だけを全モデルで統一する
#   - モデル固有の固定値は各モデルクラス内に置く
#   - 例外処理と確認用printは置かない
#
# Configから受け取る定数:
#
#   MODEL_NAME
#   NUM_CLASSES
#   CLASS_NAMES
#   DEVICE_NAME
#   USE_PRETRAINED_WEIGHTS
#   USE_ASPP
#
# 後続セルへ渡す変数:
#
#   model_result
#   model
#   DEVICE
#   MODEL_METADATA
#
# create()の統一返り値:
#
#   {
#       "model": model,
#       "device": device,
#       "model_name": model_name,
#       "model_family": model_family,
#       "num_classes": num_classes,
#       "class_names": class_names,
#   }
# ============================================================


from pathlib import Path
import subprocess
import sys

import torch
import torch.nn as nn


# ============================================================
# ASPP
# ============================================================
#
# ASPP（Atrous Spatial Pyramid Pooling）は、
# dilationの異なる畳み込みを並列に並べるモジュールです。
#
# dilationは、畳み込みカーネルの要素間に空ける間隔です。
# dilationが大きいほど、同じ3x3カーネルでも
# 広い範囲（受容野）の特徴を一度に見ることができます。
# 解像度を下げずに文脈情報を集められるのが利点です。
#
# この実装の分岐構成:
#
#   分岐1: 1x1畳み込み
#          位置ごとのチャンネル変換だけを行います。
#   分岐2: 3x3畳み込み dilation=2
#   分岐3: 3x3畳み込み dilation=4
#   分岐4: 3x3畳み込み dilation=6
#
# backbone末尾の特徴マップは20x20（入力640の場合）しかないため、
# DeepLabで使われるdilation=12や18は大きすぎます。
# ここでは特徴マップの大きさに合わせて2/4/6を採用します。
#
# 各分岐の出力チャンネルは出力チャンネルの1/4とし、
# 4分岐を結合すると出力チャンネル数に一致します。
# 最後に1x1畳み込みで分岐同士の情報を混ぜ合わせます。
#
# ============================================================

class ASPP(nn.Module):
    """異なるdilationの畳み込みを並列に並べ、特徴を結合します。"""

    def __init__(self, in_channels, out_channels, dilations=(2, 4, 6)):
        """分岐ごとの畳み込みと、結合後の畳み込みを作成します。"""
        super().__init__()

        # 分岐は「1x1が1つ + dilation付き3x3が複数」です。
        # 各分岐の出力チャンネルは、結合後に出力チャンネル数へ
        # そろうよう均等に分割します。
        branch_count = 1 + len(dilations)
        branch_channels = out_channels // branch_count

        # 分岐1: 1x1畳み込みです。
        # 空間方向は見ず、チャンネル方向の変換だけを行います。
        self.branch_1x1 = self.aspp_branch(
            in_channels=in_channels,
            out_channels=branch_channels,
            kernel_size=1,
            dilation=1,
        )

        # 分岐2以降: dilation付き3x3畳み込みです。
        # paddingをdilationと同じ値にすることで、
        # 入力と出力の縦横サイズを一致させます。
        self.branches_dilated = nn.ModuleList(
            [
                self.aspp_branch(
                    in_channels=in_channels,
                    out_channels=branch_channels,
                    kernel_size=3,
                    dilation=dilation,
                )
                for dilation in dilations
            ]
        )

        # 結合後の1x1畳み込みです。
        # 受容野の異なる分岐同士の情報を混ぜ合わせます。
        self.fuse = self.aspp_branch(
            in_channels=branch_channels * branch_count,
            out_channels=out_channels,
            kernel_size=1,
            dilation=1,
        )

    def aspp_branch(self, in_channels, out_channels, kernel_size, dilation):
        """畳み込み・BatchNorm・SiLUの組を1分岐分作成します。"""
        padding = dilation if kernel_size == 3 else 0

        return nn.Sequential(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                padding=padding,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        """全分岐の出力を結合し、1x1畳み込みで混ぜ合わせます。"""
        branch_outputs = [self.branch_1x1(x)]

        for branch in self.branches_dilated:
            branch_outputs.append(branch(x))

        # チャンネル方向（dim=1）に結合します。
        concatenated = torch.cat(branch_outputs, dim=1)

        return self.fuse(concatenated)


# ============================================================
# YOLOv5
# ============================================================

class YOLOv5:
    """従来型のアンカーありYOLOv5sを作成する専用クラスです。"""

    def __init__(self):
        """Configの共通設定とYOLOv5固有の固定設定を保持します。"""

        # Configから受け取るモデル共通設定です。
        self.selected_model_name = MODEL_NAME
        self.num_classes = NUM_CLASSES
        self.class_names = CLASS_NAMES
        self.device_name = DEVICE_NAME
        self.use_pretrained_weights = USE_PRETRAINED_WEIGHTS
        self.use_aspp = USE_ASPP

        # YOLOv5固有設定です。
        # YOLOv5を変更するときだけ、このクラス内を編集します。
        self.model_name = "yolov5s"
        self.model_family = "yolov5"
        self.repository_version = "v7.0"
        self.repository_url = "https://github.com/ultralytics/yolov5.git"
        self.repository_directory = Path("/kaggle/working/yolov5")
        self.model_config_name = "yolov5s.yaml"
        self.pretrained_weights_name = "yolov5s.pt"

        # ASPPで使用するdilationの一覧です。
        # backbone末尾の特徴マップ（20x20）に合わせた値です。
        self.aspp_dilations = (2, 4, 6)

        # YOLOv5モデル設定ファイルのパスです。
        self.model_config_path = (
            self.repository_directory
            / "models"
            / self.model_config_name
        )

        # create()内で順番に作成する部品です。
        self.device = None
        self.model = None

    def yolov5_repository(self):
        """固定バージョンのYOLOv5リポジトリを準備します。"""
        if not self.repository_directory.exists():
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--branch",
                    self.repository_version,
                    "--depth",
                    "1",
                    self.repository_url,
                    str(self.repository_directory),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

    def yolov5_python_path(self):
        """YOLOv5リポジトリをNotebookからimport可能にします。"""
        repository_path = str(self.repository_directory)

        if repository_path not in sys.path:
            sys.path.insert(0, repository_path)

    def yolov5_device(self):
        """Configの共通指定からモデルを配置するdeviceを作ります。"""
        if self.device_name == "auto":
            selected_device_name = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )
        else:
            selected_device_name = self.device_name

        self.device = torch.device(selected_device_name)

    def yolov5_detection_model(self):
        """固定したYAMLから顔検出用YOLOv5sを作ります。"""
        from models.yolo import DetectionModel

        self.model = DetectionModel(
            cfg=str(self.model_config_path),
            ch=3,
            nc=self.num_classes,
            anchors=None,
        )

    def yolov5_aspp_replace(self):
        """有効な場合だけ、backbone末尾のSPPFをASPPへ置き換えます。"""
        if not self.use_aspp:
            return

        from models.common import SPPF

        # DetectionModel.modelは層を順番に並べたSequentialです。
        # SPPFはbackboneの末尾に1つだけ存在します。
        for layer_index, layer in enumerate(self.model.model):
            if not isinstance(layer, SPPF):
                continue

            # 入力・出力チャンネル数はSPPFから引き継ぎます。
            # これによりneck以降の構造を変更せずに済みます。
            in_channels = layer.cv1.conv.in_channels
            out_channels = layer.cv2.conv.out_channels

            aspp = ASPP(
                in_channels=in_channels,
                out_channels=out_channels,
                dilations=self.aspp_dilations,
            )

            # YOLOv5のforwardは、各層のf（入力元の層番号）と
            # i（自身の層番号）を使って接続をたどります。
            # 置き換えた層にも同じ属性を持たせる必要があります。
            aspp.f = layer.f
            aspp.i = layer.i
            aspp.type = "ASPP"

            self.model.model[layer_index] = aspp
            break

    def yolov5_pretrained_weights(self):
        """有効な場合だけ、構造が一致するCOCO事前学習重みを読み込みます。"""
        if not self.use_pretrained_weights:
            return

        from utils.downloads import attempt_download
        from utils.general import intersect_dicts

        weights_path = attempt_download(
            self.pretrained_weights_name
        )

        checkpoint = torch.load(
            weights_path,
            map_location="cpu",
            weights_only=False,
        )

        pretrained_state_dict = (
            checkpoint["model"]
            .float()
            .state_dict()
        )

        compatible_state_dict = intersect_dicts(
            pretrained_state_dict,
            self.model.state_dict(),
            exclude=["anchor"],
        )

        self.model.load_state_dict(
            compatible_state_dict,
            strict=False,
        )

    def yolov5_detection_setting(self):
        """クラス情報を設定し、モデルを学習用deviceへ配置します。"""
        self.model.nc = self.num_classes
        self.model.names = self.class_names
        self.model = self.model.to(self.device)
        self.model.train()

    def yolov5_result(self):
        """YOLOv5の作成結果を全モデル共通の形式へまとめます。"""
        return {
            "model": self.model,
            "device": self.device,
            "model_name": self.model_name,
            "model_family": self.model_family,
            "num_classes": self.num_classes,
            "class_names": self.class_names,
        }

    def create(self):
        """YOLOv5専用部品を順番に実行し、完成モデルを返します。"""
        self.yolov5_repository()
        self.yolov5_python_path()
        self.yolov5_device()
        self.yolov5_detection_model()

        # ASPPへの置き換えは、事前学習重みの読み込み前に行います。
        # 重み読み込みは形状が一致するものだけを取り込むため、
        # ASPP部分はランダム初期化のまま残ります。
        self.yolov5_aspp_replace()

        self.yolov5_pretrained_weights()
        self.yolov5_detection_setting()

        return self.yolov5_result()


# ============================================================
# Model Select
# ============================================================
#
# ConfigのMODEL_NAMEで使用するハードクラスを選択します。
# モデルを追加するときは、独立したモデルクラスと選択分岐を追加します。
# 例外処理や共通Factoryは使用しません。
#
# ============================================================

if MODEL_NAME == "yolov5":
    detector = YOLOv5()


# ============================================================
# Model Create
# ============================================================

model_result = detector.create()


# ============================================================
# Output
# ============================================================

model = model_result["model"]
DEVICE = model_result["device"]

MODEL_METADATA = {
    "model_name": model_result["model_name"],
    "model_family": model_result["model_family"],
    "num_classes": model_result["num_classes"],
    "class_names": model_result["class_names"],
}
