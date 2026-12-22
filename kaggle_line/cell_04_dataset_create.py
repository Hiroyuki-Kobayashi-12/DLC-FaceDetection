# Cell 4 Dataset Create
# ============================================================
#
# このセルの役割:
#
#   WIDER FACEのJSONと画像を読み込み、
#   学習用とValidation用のDataset / DataLoaderを作成します。
#
# Datasetは難易度別に分割しません。
#
#   train_loader:
#     valid_bbox=True かつ valid_for_training=True の顔を使用します。
#
#   val_loader:
#     valid_bbox=True の顔をすべて使用します。
#
# 学習用とValidation用で使う顔が異なる理由:
#
#   学習では、極端に小さい・隠れているなど
#   学習に適さない顔（valid_for_training=False）を除きます。
#   悪いお手本で学習すると、モデルの判断がぶれるためです。
#
#   Validationでは、評価を公平にするために
#   valid_bbox=Trueの顔をすべて使います。
#   学習で除いた難しい顔も、評価では数えます。
#
# Validationでは、各bboxに対応する難易度情報を
# target["levels"]へ残します。
#
# 例:
#
#   target["levels"] = [
#       ["easy", "medium", "hard"],
#       ["medium", "hard"],
#       ["hard"],
#   ]
#
# boxes、labels、face_indices、levelsは同じ順番で対応します。
# 難易度別のLoss計算や評価は後続処理で行います。
#
# 1サンプルの作成順序:
#
#   画像とアノテーションの読み込み
#   -> 640x640へリサイズ（bboxも同じ比率で変換）
#   -> オーギュメンテーション（学習用のみ）
#   -> Tensor変換（0から1のCHW形式）
#
# リサイズは縦横比を保たない引き伸ばし方式です。
# 画像は歪みますが、bboxの変換が単純な倍率計算で済み、
# 学習時と評価時で同じ変換を使うため比較は公平です。
# 余白を付けるletterbox方式に変える場合は、
# 評価側（tools）も合わせて変更する必要があります。
#
# Configから受け取る定数:
#
#   IMAGE_SIZE
#   BATCH_SIZE
#   NUM_WORKERS
#   PIN_MEMORY
#
# 前セルから受け取る変数:
#
#   train_augmentation
#     学習画像とtargetを同時変換するオーギュメンテーションです。
#     Noneの場合はオーギュメンテーションを適用しません。
#
# Validationにはオーギュメンテーションを適用しません。
#
# 後続セルへ渡す変数:
#
#   train_dataset
#   val_dataset
#   train_loader
#   val_loader
#
# ============================================================


from pathlib import Path
import json

import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader


# ============================================================
# WIDER FACE Dataset
# ============================================================

class WiderFaceDataset(Dataset):
    """WIDER FACEの画像と顔bboxを読み込むDatasetです。"""

    def __init__(self, split, augmentation=None):
        """split、オーギュメンテーション、サンプル一覧を準備します。"""
        self.split = split
        self.augmentation = augmentation
        self.image_size = IMAGE_SIZE

        self.input_root = Path("/kaggle/input")
        self.dataset_root = self.widerface_dataset_root()

        self.image_directory = (
            self.dataset_root
            / self.split
            / "image"
        )

        self.annotation_directory = (
            self.dataset_root
            / self.split
            / "anno"
        )

        self.annotation_files = self.widerface_annotation_files()

    def widerface_dataset_root(self):
        """trainとvalを持つWIDER FACE Datasetのルートを取得します。

        KaggleではDatasetの配置パスが環境によって変わるため、
        パスを固定せず、train/valの構成を持つフォルダを探します。
        """
        for path in self.input_root.rglob("*"):
            if not path.is_dir():
                continue

            required_directories = [
                path / "train" / "image",
                path / "train" / "anno",
                path / "val" / "image",
                path / "val" / "anno",
            ]

            if all(
                directory.exists()
                for directory in required_directories
            ):
                return path

    def widerface_annotation_files(self):
        """splitに対応するJSONファイルを一定の順番で取得します。"""
        return sorted(
            self.annotation_directory.rglob("*.json")
        )

    def widerface_load_annotation(self, annotation_path):
        """画像1枚分のJSONを読み込みます。"""
        with open(
            annotation_path,
            "r",
            encoding="utf-8",
        ) as file:
            return json.load(file)

    def widerface_face_is_target(self, face):
        """splitに応じて学習またはValidationで使用する顔を選びます。

        valid_bboxがFalseの顔は、座標が壊れているなど
        使えないデータのため、どちらでも除きます。
        学習用ではさらにvalid_for_trainingがTrueの顔だけを使います。
        """
        if not face["valid_bbox"]:
            return False

        if self.split == "train":
            return face["valid_for_training"]

        return True

    def widerface_target(self, annotation):
        """faces配列からbbox、ラベル、顔番号、難易度を作成します。

        4つの項目は同じ順番で対応します。
        ラベルは顔検出のため全て0です。
        face_indicesは元データの顔番号で、評価時に
        どの顔を検出できたかを追跡するために使います。
        """
        boxes = []
        labels = []
        face_indices = []
        levels = []

        for face in annotation["faces"]:
            if not self.widerface_face_is_target(face):
                continue

            box = face["bbox"]["xyxy"]

            if box is None:
                continue

            boxes.append(box)
            labels.append(0)
            face_indices.append(face["face_index"])
            levels.append(list(face["levels"]))

        if len(boxes) == 0:
            boxes_tensor = torch.zeros(
                (0, 4),
                dtype=torch.float32,
            )

            labels_tensor = torch.zeros(
                (0,),
                dtype=torch.long,
            )

            face_indices_tensor = torch.zeros(
                (0,),
                dtype=torch.long,
            )

        else:
            boxes_tensor = torch.tensor(
                boxes,
                dtype=torch.float32,
            )

            labels_tensor = torch.tensor(
                labels,
                dtype=torch.long,
            )

            face_indices_tensor = torch.tensor(
                face_indices,
                dtype=torch.long,
            )

        return {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "face_indices": face_indices_tensor,
            "levels": levels,
        }

    def widerface_image(self, annotation):
        """JSONの相対パスからPIL RGB画像を読み込みます。"""
        relative_path = annotation["image"]["relative_path"]
        image_path = self.image_directory / relative_path

        return Image.open(image_path).convert("RGB")

    def widerface_resize(self, image, boxes):
        """画像を正方形へリサイズし、bboxも同じ比率で変換します。

        縦横で倍率が異なる引き伸ばし方式のため、
        x座標とy座標で別々の倍率を掛けます。
        """
        original_width, original_height = image.size

        scale_x = self.image_size / original_width
        scale_y = self.image_size / original_height

        image = image.resize(
            (self.image_size, self.image_size),
            Image.Resampling.BILINEAR,
        )

        boxes = boxes.clone()

        if boxes.shape[0] > 0:
            boxes[:, [0, 2]] *= scale_x
            boxes[:, [1, 3]] *= scale_y

        return image, boxes

    def widerface_augmentation(self, image, target):
        """画像とtargetへ、設定順のオーギュメンテーションを適用します。"""
        if self.augmentation is None:
            return image, target

        return self.augmentation.apply(
            image=image,
            target=target,
        )

    def widerface_image_tensor(self, image):
        """PIL RGB画像を0から1のCHW FloatTensorへ変換します。

        モデル入力の標準形式です。
        画素値0から255を255で割って0から1にし、
        軸の順番をHWC（高さ・幅・チャンネル）から
        CHW（チャンネル・高さ・幅）へ並べ替えます。
        """
        image_array = np.asarray(
            image,
            dtype=np.float32,
        ) / 255.0

        return torch.from_numpy(
            image_array
        ).permute(2, 0, 1).contiguous()

    def widerface_sample(self, index):
        """1サンプルを構成する各部品を順番に作成します。"""
        annotation_path = self.annotation_files[index]
        annotation = self.widerface_load_annotation(
            annotation_path
        )

        image = self.widerface_image(annotation)
        target = self.widerface_target(annotation)

        image, target["boxes"] = self.widerface_resize(
            image,
            target["boxes"],
        )

        # 画像とbboxのリサイズ完了後、Tensor化の直前に適用します。
        # 画像位置を変える処理では、augmentation側でtarget["boxes"]も
        # 同じ変換を行い、labels、face_indices、levelsとの対応を維持します。
        image, target = self.widerface_augmentation(
            image,
            target,
        )

        image = self.widerface_image_tensor(image)

        target["split"] = self.split
        target["image_relative_path"] = annotation["image"]["relative_path"]
        target["image_width"] = int(annotation["image"]["width"])
        target["image_height"] = int(annotation["image"]["height"])

        return image, target

    def __len__(self):
        """Datasetに含まれる画像数を返します。"""
        return len(self.annotation_files)

    def __getitem__(self, index):
        """指定indexの画像Tensorとtargetを返します。"""
        return self.widerface_sample(index)


# ============================================================
# DataLoader
# ============================================================

class WiderFaceDataLoader:
    """WIDER FACEのDatasetとDataLoaderを作成する専用クラスです。"""

    def widerface_collate(self, batch):
        """bbox数が異なるtargetをlistのまままとめます。

        画像ごとに顔の数が異なるため、targetは
        1つのTensorに積み重ねることができません。
        Loss側がlist形式を受け取る設計のため、そのまま渡します。
        """
        images, targets = zip(*batch)

        return list(images), list(targets)

    def widerface_dataset(self, split, augmentation=None):
        """splitとaugmentationに対応するDatasetを作成します。"""
        return WiderFaceDataset(
            split=split,
            augmentation=augmentation,
        )

    def widerface_loader(self, dataset, shuffle):
        """指定DatasetからDataLoaderを作成します。"""
        return DataLoader(
            dataset=dataset,
            batch_size=BATCH_SIZE,
            shuffle=shuffle,
            num_workers=NUM_WORKERS,
            collate_fn=self.widerface_collate,
            pin_memory=PIN_MEMORY,
        )

    def create(self):
        """学習用とValidation用のDataset / DataLoaderを作成します。"""
        train_dataset = self.widerface_dataset(
            split="train",
            augmentation=train_augmentation,
        )

        val_dataset = self.widerface_dataset(
            split="val",
            augmentation=None,
        )

        train_loader = self.widerface_loader(
            dataset=train_dataset,
            shuffle=True,
        )

        val_loader = self.widerface_loader(
            dataset=val_dataset,
            shuffle=False,
        )

        return {
            "train_dataset": train_dataset,
            "val_dataset": val_dataset,
            "train_loader": train_loader,
            "val_loader": val_loader,
        }


# ============================================================
# Dataset / DataLoader Create
# ============================================================

# オーギュメンテーション作成セルをまだ実行していない場合も、
# 既存どおりオーギュメンテーションなしでDatasetを作成できます。
if "train_augmentation" not in globals():
    train_augmentation = None

widerface_data = WiderFaceDataLoader()
dataset_result = widerface_data.create()


# ============================================================
# Output
# ============================================================

train_dataset = dataset_result["train_dataset"]
val_dataset = dataset_result["val_dataset"]
train_loader = dataset_result["train_loader"]
val_loader = dataset_result["val_loader"]
