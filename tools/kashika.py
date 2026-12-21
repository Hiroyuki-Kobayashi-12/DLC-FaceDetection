from pathlib import Path
import json
import random

from PIL import Image, ImageDraw


# ============================================================
# 設定
# ============================================================

BASE_DIR = "C:\\Users\\t-yasui\\Documents\\DLC\\Git連携\\本番\\DLC-FaceDetection"

JSON_PATH = Path(r"C:\Users\t-yasui\Documents\DLC\Git連携\本番\DLC-FaceDetection\data\widerface_pytorch_json\train\anno\0--Parade\0_Parade_Parade_0_702.json")
IMAGE_PATH = Path(r"C:\Users\t-yasui\Documents\DLC\Git連携\本番\DLC-FaceDetection\data\widerface_pytorch_json\train\image\0--Parade\0_Parade_Parade_0_702.jpg")

OUTPUT_PATH = "C:\\Users\\t-yasui\\Documents\\DLC\\Git連携\\本番\\DLC-FaceDetection\\tools\\partial_occlusion_applied3.jpg"

# 学習時の設定に合わせる
OCCLUSION_PROBABILITY = 1.00
MIN_OCCLUSION_RATIO = 0.30
MAX_OCCLUSION_RATIO = 0.30

# 可視化用の遮蔽色
OCCLUSION_COLOR = (80, 80, 80)

# 同じ結果を再現したい場合に固定
RANDOM_SEED = 14


# ============================================================
# 顔1個に部分遮蔽を適用
# ============================================================

def apply_occlusion_to_face(
    draw,
    bbox,
    direction,
    ratio,
    fill_color,
):
    """
    顔のバウンディングボックスの端を遮蔽する。

    bbox:
        [xmin, ymin, xmax, ymax]

    direction:
        top / bottom / left / right
    """

    xmin, ymin, xmax, ymax = map(int, bbox)

    face_width = xmax - xmin
    face_height = ymax - ymin

    if face_width <= 0 or face_height <= 0:
        return None

    if direction == "top":
        occlusion_height = max(
            1,
            round(face_height * ratio),
        )

        occlusion_bbox = (
            xmin,
            ymin,
            xmax,
            ymin + occlusion_height,
        )

    elif direction == "bottom":
        occlusion_height = max(
            1,
            round(face_height * ratio),
        )

        occlusion_bbox = (
            xmin,
            ymax - occlusion_height,
            xmax,
            ymax,
        )

    elif direction == "left":
        occlusion_width = max(
            1,
            round(face_width * ratio),
        )

        occlusion_bbox = (
            xmin,
            ymin,
            xmin + occlusion_width,
            ymax,
        )

    elif direction == "right":
        occlusion_width = max(
            1,
            round(face_width * ratio),
        )

        occlusion_bbox = (
            xmax - occlusion_width,
            ymin,
            xmax,
            ymax,
        )

    else:
        raise ValueError(
            f"不明な方向です: {direction}"
        )

    draw.rectangle(
        occlusion_bbox,
        fill=fill_color,
    )

    return occlusion_bbox


# ============================================================
# 全顔へランダムに適用
# ============================================================

def apply_partial_occlusion_from_json(
    image_path,
    json_path,
    output_path,
):
    random.seed(RANDOM_SEED)

    image = Image.open(image_path).convert("RGB")

    with open(json_path, "r", encoding="utf-8") as file:
        annotation = json.load(file)

    expected_size = (
        annotation["image"]["width"],
        annotation["image"]["height"],
    )

    if image.size != expected_size:
        raise ValueError(
            "画像サイズがアノテーションと一致しません。\n"
            f"画像: {image.size}\n"
            f"JSON: {expected_size}"
        )

    output_image = image.copy()
    draw = ImageDraw.Draw(output_image)

    applied_faces = []

    for face in annotation["faces"]:
        # 無効な顔は除外
        if not face.get("valid_bbox", False):
            continue

        if not face.get("valid_for_training", False):
            continue

        # 学習時と同じ確率で適用
        if random.random() >= OCCLUSION_PROBABILITY:
            continue

        bbox = face["bbox"]["xyxy"]

        direction = random.choice(
            ["top", "bottom", "left", "right"]
        )

        ratio = random.uniform(
            MIN_OCCLUSION_RATIO,
            MAX_OCCLUSION_RATIO,
        )

        occlusion_bbox = apply_occlusion_to_face(
            draw=draw,
            bbox=bbox,
            direction=direction,
            ratio=ratio,
            fill_color=OCCLUSION_COLOR,
        )

        if occlusion_bbox is None:
            continue

        applied_faces.append(
            {
                "face_index": face["face_index"],
                "direction": direction,
                "ratio": ratio,
                "face_bbox": bbox,
                "occlusion_bbox": occlusion_bbox,
            }
        )

    output_image.save(
        output_path,
        quality=95,
    )

    print(f"全顔数: {len(annotation['faces'])}")
    print(f"部分遮蔽を適用した顔数: {len(applied_faces)}")
    print(f"出力先: {output_path}")

    for result in applied_faces[:10]:
        print(
            f"face_index={result['face_index']}, "
            f"方向={result['direction']}, "
            f"遮蔽率={result['ratio'] * 100:.1f}%"
        )


if __name__ == "__main__":
    apply_partial_occlusion_from_json(
        image_path=IMAGE_PATH,
        json_path=JSON_PATH,
        output_path=OUTPUT_PATH,
    )