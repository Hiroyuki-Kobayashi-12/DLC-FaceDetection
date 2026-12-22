# Cell 3 Augmentation Create
# ============================================================
#
# このセルの役割:
#
#   ConfigのTRAIN_AUGMENTATIONSに記載された順番で、
#   学習画像へ適用するオーギュメンテーションを作成します。
#
#   画像の位置を変更する処理では、bboxも同時に変換します。
#   色や画質だけを変更する処理では、bboxを変更しません。
#
# オーギュメンテーションの目的:
#
#   学習画像をランダムに変形させ、見た目のバリエーションを増やすことで、
#   モデルが学習データの暗記ではなく、顔の本質的な特徴を学ぶようにします。
#   同じ画像でもエポックごとに違う見た目になるため、
#   実質的にデータ量が増えたのと同じ効果があります。
#
# 処理の分類:
#
#   幾何系（bboxも変換する）:
#     random_crop      切り取り＋拡大。小さい顔を大きく見せる
#     horizontal_flip  左右反転。顔は左右対称に近いため安全
#
#   色・画質系（bboxは変えない）:
#     brightness       明るさ
#     contrast         コントラスト（明暗の差）
#     saturation       色の鮮やかさ
#     sharpness        鮮明さ
#     gaussian_blur    ぼかし（ピンボケや小さい顔の再現）
#     gaussian_noise   ノイズ（暗い場所の撮影ノイズの再現）
#     grayscale        白黒化（色に頼らない学習）
#
# 順番の考え方:
#
#   幾何系を先に、色・画質系を後に適用します。
#   切り取りで顔が消えた後に色を変えても無駄がないためです。
#
# 注意:
#
#   強すぎるオーギュメンテーションは、実在しない見た目の画像を
#   学習させることになり、かえって精度を下げます。
#   「現実に起こりうる変化の範囲内」に収めるのが原則です。
#   適用結果はvisualize_train_augmentation()のプレビューで確認します。
#
# Configから受け取る定数:
#
#   TRAIN_AUGMENTATIONS
#   SEED                         任意
#
# Configの記載例:
#
#   TRAIN_AUGMENTATIONS = [
#       {
#           "name": "random_crop",
#           "probability": 0.5,
#           "min_scale": 0.5,
#           "max_scale": 1.0,
#           "min_visible_ratio": 0.3,
#       },
#       {
#           "name": "horizontal_flip",
#           "probability": 0.5,
#       },
#       {
#           "name": "brightness",
#           "probability": 0.3,
#           "min_factor": 0.8,
#           "max_factor": 1.2,
#       },
#       {
#           "name": "contrast",
#           "probability": 0.3,
#           "min_factor": 0.8,
#           "max_factor": 1.2,
#       },
#       {
#           "name": "gaussian_noise",
#           "probability": 0.2,
#           "min_stddev": 3.0,
#           "max_stddev": 12.0,
#       },
#   ]
#
# 上記は、次の順番で実行します。
#
#   1. random_crop
#   2. horizontal_flip
#   3. brightness
#   4. contrast
#   5. gaussian_noise
#
# 後続セルへ渡すもの:
#
#   train_augmentation
#   visualize_train_augmentation()
#
# Dataset側の適用位置:
#
#   画像とbboxのリサイズ
#   -> オーギュメンテーション
#   -> Tensor変換
#
# ============================================================

import random
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps


# ============================================================
# Data Augmentation
# ============================================================

class DataAugmentation:
    """Config配列に記載された順番で画像とtargetを変換します。

    処理名とメソッドの対応表を持つことで、
    Configへ新しい処理を追加するときは
    「メソッドを書いて対応表へ1行足す」だけで済む形にしています。
    設定の検証は作成時にまとめて行い、
    学習の途中で設定ミスに気づく事態を防ぎます。
    """

    def __init__(self, augmentation_configs, seed=None):
        """設定一覧、乱数生成器、処理名と関数の対応を準備します。"""
        self.augmentation_configs = list(augmentation_configs)
        self.random = random.Random(seed)

        self.augmentation_methods = {
            "random_crop": self.random_crop,
            "horizontal_flip": self.horizontal_flip,
            "brightness": self.brightness,
            "contrast": self.contrast,
            "saturation": self.saturation,
            "sharpness": self.sharpness,
            "gaussian_blur": self.gaussian_blur,
            "grayscale": self.grayscale,
            "gaussian_noise": self.gaussian_noise,
        }

        self.validate_configs()

    def validate_probability(self, probability, augmentation_name):
        """適用確率が0以上1以下であることを確認します。"""
        if not 0.0 <= probability <= 1.0:
            raise ValueError(
                f"{augmentation_name}: probability must be between 0 and 1. "
                f"value={probability}"
            )

    def validate_factor_range(self, config, augmentation_name):
        """画像調整倍率の最小値と最大値を確認します。"""
        if "min_factor" not in config or "max_factor" not in config:
            raise ValueError(
                f"{augmentation_name}: min_factor and max_factor are required."
            )

        min_factor = float(config["min_factor"])
        max_factor = float(config["max_factor"])

        if min_factor < 0.0:
            raise ValueError(
                f"{augmentation_name}: min_factor must be 0 or greater."
            )

        if min_factor > max_factor:
            raise ValueError(
                f"{augmentation_name}: min_factor must not exceed max_factor."
            )

    def validate_radius_range(self, config):
        """Gaussian Blurの半径の最小値と最大値を確認します。"""
        if "min_radius" not in config or "max_radius" not in config:
            raise ValueError(
                "gaussian_blur: min_radius and max_radius are required."
            )

        min_radius = float(config["min_radius"])
        max_radius = float(config["max_radius"])

        if min_radius < 0.0:
            raise ValueError(
                "gaussian_blur: min_radius must be 0 or greater."
            )

        if min_radius > max_radius:
            raise ValueError(
                "gaussian_blur: min_radius must not exceed max_radius."
            )

    def validate_config(self, config):
        """オーギュメンテーション設定1件を検証します。"""
        if not isinstance(config, dict):
            raise TypeError("Each augmentation config must be dict.")

        if "name" not in config:
            raise ValueError("Augmentation config requires name.")

        augmentation_name = str(config["name"])

        if augmentation_name not in self.augmentation_methods:
            raise ValueError(
                f"Unknown augmentation: {augmentation_name}"
            )

        probability = float(config.get("probability", 1.0))
        self.validate_probability(
            probability=probability,
            augmentation_name=augmentation_name,
        )

        factor_augmentations = {
            "brightness",
            "contrast",
            "saturation",
            "sharpness",
        }

        if augmentation_name in factor_augmentations:
            self.validate_factor_range(
                config=config,
                augmentation_name=augmentation_name,
            )

        if augmentation_name == "gaussian_blur":
            self.validate_radius_range(config)

        if augmentation_name == "gaussian_noise":
            self.validate_stddev_range(config)

        if augmentation_name == "random_crop":
            self.validate_crop_config(config)

    def validate_crop_config(self, config):
        """ランダムクロップの切り取り割合と残存率の下限を確認します。"""
        required_keys = ["min_scale", "max_scale", "min_visible_ratio"]

        for key in required_keys:
            if key not in config:
                raise ValueError(
                    f"random_crop: {key} is required."
                )

        min_scale = float(config["min_scale"])
        max_scale = float(config["max_scale"])
        min_visible_ratio = float(config["min_visible_ratio"])

        if not 0.0 < min_scale <= 1.0:
            raise ValueError(
                "random_crop: min_scale must be greater than 0 "
                f"and at most 1. value={min_scale}"
            )

        if not 0.0 < max_scale <= 1.0:
            raise ValueError(
                "random_crop: max_scale must be greater than 0 "
                f"and at most 1. value={max_scale}"
            )

        if min_scale > max_scale:
            raise ValueError(
                "random_crop: min_scale must not exceed max_scale."
            )

        if not 0.0 <= min_visible_ratio <= 1.0:
            raise ValueError(
                "random_crop: min_visible_ratio must be between 0 and 1. "
                f"value={min_visible_ratio}"
            )

    def validate_configs(self):
        """Config配列を記載順に検証します。"""
        for config in self.augmentation_configs:
            self.validate_config(config)

    def should_apply(self, config):
        """設定された確率に従って処理を適用するか決定します。"""
        probability = float(config.get("probability", 1.0))
        random_value = self.random.random()
        return random_value < probability

    def random_factor(self, config):
        """設定範囲から画像調整倍率を1つ選びます。"""
        min_factor = float(config["min_factor"])
        max_factor = float(config["max_factor"])
        return self.random.uniform(min_factor, max_factor)

    def random_crop(self, image, target, config):
        """画像の一部を切り取り、元の大きさへ戻してbboxも変換します。

        切り取り後に元の大きさへ拡大するため、
        小さい顔が相対的に大きく見えるようになります。
        切り取り範囲の外へはみ出した顔は、
        見えている面積の割合が下限未満の場合に除外します。
        除外する場合はlabels、face_indices、levelsも
        同じ順番で対応するよう一緒に取り除きます。
        """
        image_width, image_height = image.size

        # 切り取る一辺の割合を範囲内からランダムに選びます。
        min_scale = float(config["min_scale"])
        max_scale = float(config["max_scale"])
        scale = self.random.uniform(min_scale, max_scale)

        crop_width = max(1, int(image_width * scale))
        crop_height = max(1, int(image_height * scale))

        # 切り取り範囲の左上座標をランダムに選びます。
        crop_x1 = self.random.randint(0, image_width - crop_width)
        crop_y1 = self.random.randint(0, image_height - crop_height)
        crop_x2 = crop_x1 + crop_width
        crop_y2 = crop_y1 + crop_height

        # 画像を切り取り、元の大きさへ戻します。
        # リサイズ方法はDataset側とそろえてBILINEARを使います。
        transformed_image = image.crop(
            (crop_x1, crop_y1, crop_x2, crop_y2)
        ).resize(
            (image_width, image_height),
            Image.Resampling.BILINEAR,
        )

        # 切り取り範囲を元の大きさへ戻すときの倍率です。
        scale_x = image_width / crop_width
        scale_y = image_height / crop_height

        min_visible_ratio = float(config["min_visible_ratio"])

        transformed_boxes = []
        keep_indices = []

        for box_index, box in enumerate(target["boxes"].tolist()):
            x1, y1, x2, y2 = box
            original_area = (x2 - x1) * (y2 - y1)

            if original_area <= 0:
                continue

            # 切り取り範囲と重なる部分だけを残します。
            clipped_x1 = max(x1, crop_x1)
            clipped_y1 = max(y1, crop_y1)
            clipped_x2 = min(x2, crop_x2)
            clipped_y2 = min(y2, crop_y2)

            if clipped_x2 <= clipped_x1 or clipped_y2 <= clipped_y1:
                continue

            # 顔の見えている面積の割合が下限未満なら除外します。
            # ほとんど切れてしまった顔を学習させると、
            # 顔の一部だけを顔として覚えてしまうためです。
            visible_area = (
                (clipped_x2 - clipped_x1)
                * (clipped_y2 - clipped_y1)
            )
            visible_ratio = visible_area / original_area

            if visible_ratio < min_visible_ratio:
                continue

            # 切り取り範囲の左上を原点にそろえ、拡大倍率を掛けます。
            transformed_boxes.append(
                [
                    (clipped_x1 - crop_x1) * scale_x,
                    (clipped_y1 - crop_y1) * scale_y,
                    (clipped_x2 - crop_x1) * scale_x,
                    (clipped_y2 - crop_y1) * scale_y,
                ]
            )
            keep_indices.append(box_index)

        transformed_target = dict(target)

        if len(transformed_boxes) == 0:
            # 残る顔がない場合も、形が(0, 4)のTensorを維持します。
            transformed_target["boxes"] = target["boxes"][:0]
        else:
            transformed_target["boxes"] = target["boxes"].new_tensor(
                transformed_boxes
            )

        # boxesと対応する項目も、同じ顔だけを残します。
        transformed_target["labels"] = target["labels"][keep_indices]
        transformed_target["face_indices"] = target["face_indices"][
            keep_indices
        ]
        transformed_target["levels"] = [
            target["levels"][box_index]
            for box_index in keep_indices
        ]

        return transformed_image, transformed_target

    def horizontal_flip(self, image, target, config):
        """画像とbboxを左右反転します。

        bboxのx座標は、画像幅から引くことで反転します。
        左端x1と右端x2が入れ替わるため、
        新しいx1 = 画像幅 - 元のx2、
        新しいx2 = 画像幅 - 元のx1 になります。
        """
        image_width = image.width
        transformed_image = ImageOps.mirror(image)
        transformed_boxes = target["boxes"].clone()

        if transformed_boxes.shape[0] > 0:
            original_x1 = transformed_boxes[:, 0].clone()
            original_x2 = transformed_boxes[:, 2].clone()

            transformed_boxes[:, 0] = image_width - original_x2
            transformed_boxes[:, 2] = image_width - original_x1

        transformed_target = dict(target)
        transformed_target["boxes"] = transformed_boxes

        return transformed_image, transformed_target

    def brightness(self, image, target, config):
        """画像の明るさをランダムな倍率で変更します。

        倍率1.0が変化なし、1.0より大きいと明るく、
        小さいと暗くなります。
        撮影環境の明るさの違いへの強さをつけます。
        """
        factor = self.random_factor(config)
        transformed_image = ImageEnhance.Brightness(image).enhance(factor)
        return transformed_image, target

    def contrast(self, image, target, config):
        """画像のコントラストをランダムな倍率で変更します。

        コントラストは明るい部分と暗い部分の差です。
        倍率が大きいと差が強く、小さいと全体が灰色に近づきます。
        逆光や曇天など、明暗条件の違いへの強さをつけます。
        """
        factor = self.random_factor(config)
        transformed_image = ImageEnhance.Contrast(image).enhance(factor)
        return transformed_image, target

    def saturation(self, image, target, config):
        """画像の色の鮮やかさをランダムな倍率で変更します。

        倍率0で白黒、1.0で変化なし、大きいほど鮮やかになります。
        カメラや照明による色味の違いへの強さをつけます。
        """
        factor = self.random_factor(config)
        transformed_image = ImageEnhance.Color(image).enhance(factor)
        return transformed_image, target

    def sharpness(self, image, target, config):
        """画像の鮮明さをランダムな倍率で変更します。

        倍率が大きいと輪郭が強調され、
        小さいとぼやけた画像になります。
        現在のConfigでは無効化されています。
        """
        factor = self.random_factor(config)
        transformed_image = ImageEnhance.Sharpness(image).enhance(factor)
        return transformed_image, target

    def gaussian_blur(self, image, target, config):
        """画像へランダムな半径のGaussian Blurを適用します。

        半径が大きいほど強くぼけます。
        ピンボケや、遠くの小さい顔がぼやけて見える状態を再現し、
        輪郭が曖昧な顔への強さをつけます。
        強くしすぎると顔の特徴自体が消えるため注意が必要です。
        """
        min_radius = float(config["min_radius"])
        max_radius = float(config["max_radius"])
        radius = self.random.uniform(min_radius, max_radius)
        transformed_image = image.filter(
            ImageFilter.GaussianBlur(radius=radius)
        )
        return transformed_image, target

    def validate_stddev_range(self, config):
        """Gaussian Noiseの標準偏差の最小値と最大値を確認します。"""
        if "min_stddev" not in config or "max_stddev" not in config:
            raise ValueError(
                "gaussian_noise: min_stddev and max_stddev are required."
            )

        min_stddev = float(config["min_stddev"])
        max_stddev = float(config["max_stddev"])

        if min_stddev < 0.0:
            raise ValueError(
                "gaussian_noise: min_stddev must be 0 or greater."
            )

        if min_stddev > max_stddev:
            raise ValueError(
                "gaussian_noise: min_stddev must not exceed max_stddev."
            )

    def gaussian_noise(self, image, target, config):
        """画像へランダムなGaussian Noiseを加えます。

        各ピクセルへ平均0のランダムな値を加えます。
        stddev（標準偏差）が大きいほどノイズが強くなります。
        暗い場所での撮影ノイズへの強さをつけます。

        ノイズ生成のSeedは、このクラスの乱数生成器から取るため、
        全体のSeedを固定すれば結果を再現できます。
        """
        min_stddev = float(config["min_stddev"])
        max_stddev = float(config["max_stddev"])
        stddev = self.random.uniform(min_stddev, max_stddev)

        image_array = np.asarray(image.convert("RGB"), dtype=np.float32)
        noise = np.random.default_rng(
            self.random.randrange(0, 2**32)
        ).normal(
            loc=0.0,
            scale=stddev,
            size=image_array.shape,
        )
        noisy_array = np.clip(image_array + noise, 0.0, 255.0).astype(
            np.uint8
        )
        transformed_image = Image.fromarray(noisy_array, mode="RGB")
        return transformed_image, target

    def grayscale(self, image, target, config):
        """画像をグレースケール化し、3チャンネルRGBへ戻します。

        色の情報を消すことで、肌色など色だけに頼らず
        形や明暗で顔を捉える学習を促します。
        モデル入力の形を変えないため、3チャンネルへ戻します。
        現在のConfigでは無効化されています。
        """
        transformed_image = ImageOps.grayscale(image).convert("RGB")
        return transformed_image, target

    def apply_one(self, image, target, config):
        """設定1件に対応する処理を、適用確率に従って実行します。"""
        if not self.should_apply(config):
            return image, target

        augmentation_name = config["name"]
        augmentation_method = self.augmentation_methods[augmentation_name]

        return augmentation_method(
            image=image,
            target=target,
            config=config,
        )

    def apply(self, image, target):
        """Config配列を上から順番に適用します。"""
        transformed_image = image
        transformed_target = target

        for config in self.augmentation_configs:
            transformed_image, transformed_target = self.apply_one(
                image=transformed_image,
                target=transformed_target,
                config=config,
            )

        return transformed_image, transformed_target


# ============================================================
# Augmentation Visualization
# ============================================================

def augmentation_image_array(image_tensor):
    """CHW TensorをMatplotlibで表示できるHWC配列へ変換します。"""
    image_array = image_tensor.detach().cpu().permute(1, 2, 0).numpy()
    return np.clip(image_array, 0.0, 1.0)


def augmentation_draw_boxes(axis, boxes):
    """オーギュメンテーション後のbboxを画像上へ描画します。"""
    for box in boxes:
        x1, y1, x2, y2 = box.detach().cpu().tolist()
        box_width = x2 - x1
        box_height = y2 - y1

        rectangle = patches.Rectangle(
            (x1, y1),
            box_width,
            box_height,
            linewidth=1.5,
            edgecolor="red",
            facecolor="none",
        )

        axis.add_patch(rectangle)


def augmentation_sample_indices(dataset_size, sample_count):
    """毎回同じ先頭サンプルを可視化対象として返します。"""
    actual_sample_count = min(sample_count, dataset_size)
    return list(range(actual_sample_count))


def augmentation_axes(row_count, column_count):
    """指定行列数のFigureと1次元axes配列を作成します。"""
    figure, axes = plt.subplots(
        row_count,
        column_count,
        figsize=(column_count * 4, row_count * 4),
    )

    axes_array = np.asarray(axes, dtype=object).reshape(-1)
    return figure, axes_array


def augmentation_show_or_close(figure, show):
    """指定に応じてFigureを表示し、最後に閉じます。"""
    if show:
        plt.show()

    plt.close(figure)


def visualize_train_augmentation(
    train_dataset,
    save_path,
    sample_count=16,
    column_count=4,
    visualization_seed=12345,
    show=False,
):
    """固定した16枚を変換し、bbox付き4x4画像として保存します。

    オーギュメンテーションが強すぎないか、
    bboxが画像とずれて変換されていないかを
    学習前に目で確認するためのプレビューです。
    毎回同じ画像・同じSeedで作るため、
    設定変更の前後を比較できます。
    """
    if sample_count <= 0:
        raise ValueError("sample_count must be greater than 0.")

    if column_count <= 0:
        raise ValueError("column_count must be greater than 0.")

    sample_indices = augmentation_sample_indices(
        dataset_size=len(train_dataset),
        sample_count=sample_count,
    )

    if len(sample_indices) == 0:
        raise ValueError("train_dataset has no samples.")

    row_count = (
        len(sample_indices) + column_count - 1
    ) // column_count

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    augmentation = train_dataset.augmentation
    original_random_state = None

    # 可視化専用Seedを使い、毎回同じ変換結果を作ります。
    # 可視化後に元の乱数状態へ戻すため、学習時の変換系列へ影響しません。
    if augmentation is not None:
        original_random_state = augmentation.random.getstate()
        augmentation.random.seed(visualization_seed)

    figure = None

    try:
        figure, axes = augmentation_axes(
            row_count=row_count,
            column_count=column_count,
        )

        for plot_index, sample_index in enumerate(sample_indices):
            image_tensor, target = train_dataset[sample_index]
            image_array = augmentation_image_array(image_tensor)
            axis = axes[plot_index]

            axis.imshow(image_array)
            augmentation_draw_boxes(
                axis=axis,
                boxes=target["boxes"],
            )
            axis.set_title(
                f"Sample {sample_index:03d} | "
                f"Faces {len(target['boxes'])}"
            )
            axis.axis("off")

        for plot_index in range(len(sample_indices), len(axes)):
            axes[plot_index].axis("off")

        figure.suptitle(
            "Training Augmentation Preview",
            fontsize=16,
        )
        figure.tight_layout()
        figure.savefig(
            save_path,
            dpi=150,
            bbox_inches="tight",
        )

        augmentation_show_or_close(
            figure=figure,
            show=show,
        )
        figure = None

    finally:
        if augmentation is not None and original_random_state is not None:
            augmentation.random.setstate(original_random_state)

        if figure is not None:
            plt.close(figure)


# ============================================================
# Train Augmentation Create
# ============================================================

# ConfigにSEEDがあれば、オーギュメンテーションの初期Seedにも使用します。
augmentation_seed = globals().get("SEED")

train_augmentation = DataAugmentation(
    augmentation_configs=TRAIN_AUGMENTATIONS,
    seed=augmentation_seed,
)
