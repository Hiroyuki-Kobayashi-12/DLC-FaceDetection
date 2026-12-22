# tools/build_viewer_data.py
# ============================================================
# 実験台帳の記録を束ねて、実験比較ビューア（viewer/）が
# 読み込むdata.jsを生成します。
#
# 使い方:
#   python tools/build_viewer_data.py
#   その後、viewer/index.htmlをブラウザで開きます。
#   viewer/open_viewer.batをダブルクリックしても同じことができます。
#
# 読み込む場所:
#   results/EXPxxx/         ローカルの全記録（詳細CSV・画像を含む）
#   shared_results/EXPxxx/  共有された軽量記録
#
# 同じEXP番号が両方にある場合は、results/側を優先し、
# 足りない項目だけshared_results/側で補います。
# 他の参加者のshared_resultsを取り込んだ場合も、そのまま表示できます。
#
# なぜdata.js方式なのか:
#   ブラウザのセキュリティ制約により、HTMLからCSVファイルを
#   直接読み込む方式は、ファイルをダブルクリックで開いた場合
#   （file://）に動きません。
#   JavaScriptファイルとして読み込む方式なら、サーバーなしで開けます。
#   CSV自体は記録・再利用用にそのまま残します。
#
# data.jsは生成物なので、GitHubへは載せません（.gitignoreで除外）。
# 実験を追加したら、このスクリプトを再実行してください。
# ============================================================

from datetime import datetime
from pathlib import Path
import csv
import json
import re


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = PROJECT_ROOT / "results"
SHARED_RESULTS_ROOT = PROJECT_ROOT / "shared_results"
VIEWER_ROOT = PROJECT_ROOT / "viewer"
DATA_JS_PATH = VIEWER_ROOT / "data.js"

DIFFICULTIES = ("easy", "medium", "hard")
RANKING_NAMES = ("fn_rate", "fn_count", "fp_count")
EXPERIMENT_PATTERN = re.compile(r"EXP\d+")


def load_experiment_json(experiment_directory):
    """experiment.jsonを読み込みます。なければフォルダ名から補います。"""
    json_path = experiment_directory / "experiment.json"

    if json_path.exists():
        with open(json_path, encoding="utf-8") as file:
            experiment = json.load(file)
    else:
        experiment = {}

    # 必須項目が欠けていてもビューアが動くよう、既定値を補います。
    experiment.setdefault("name", experiment_directory.name)
    experiment.setdefault("date", "")
    experiment.setdefault("author", "")
    experiment.setdefault("base_experiment", "")
    experiment.setdefault("changes", [])
    experiment.setdefault("notes", "")
    return experiment


def load_summary_csv(experiment_directory):
    """summary.csvを難易度をキーにした辞書で返します。"""
    csv_path = experiment_directory / "summary.csv"
    summary = {}

    if not csv_path.exists():
        return summary

    with open(csv_path, encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            difficulty = row["difficulty"]
            summary[difficulty] = {
                "ap_50": float(row["ap_50"]),
                "precision": float(row["precision"]),
                "recall": float(row["recall"]),
                "f1": float(row["f1"]),
                "tp": int(row["tp"]),
                "fp": int(row["fp"]),
                "fn": int(row["fn"]),
                "num_ground_truths": int(row["num_ground_truths"]),
            }

    return summary


def load_pr_curve_csv(experiment_directory):
    """pr_curve.csvを難易度ごとのRecall/Precision配列で返します。"""
    csv_path = experiment_directory / "pr_curve.csv"
    curves = {difficulty: {"recall": [], "precision": []}
              for difficulty in DIFFICULTIES}

    if not csv_path.exists():
        return curves

    with open(csv_path, encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            difficulty = row["difficulty"]

            if difficulty in curves:
                curves[difficulty]["recall"].append(float(row["recall"]))
                curves[difficulty]["precision"].append(
                    float(row["precision"]))

    return curves



def load_category_summary_csv(experiment_directory):
    """category_summary.csvを難易度×カテゴリの辞書で返します。

    カテゴリはWIDER FACEのeventフォルダ名（例: 0--Parade）です。
    旧形式の実験にはこのファイルがないため、その場合は空を返します。
    """
    csv_path = experiment_directory / "category_summary.csv"
    category_summary = {difficulty: {} for difficulty in DIFFICULTIES}

    if not csv_path.exists():
        return category_summary

    with open(csv_path, encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            difficulty = row["difficulty"]

            if difficulty not in category_summary:
                continue

            category_summary[difficulty][row["category"]] = {
                "ap": round(float(row["ap_50"]), 4),
                "p": round(float(row["precision"]), 4),
                "r": round(float(row["recall"]), 4),
                "f1": round(float(row["f1"]), 4),
                "tp": int(row["tp"]),
                "fp": int(row["fp"]),
                "fn": int(row["fn"]),
                "gt": int(row["num_ground_truths"]),
                "images": int(row["num_images"]),
            }

    return category_summary


def load_per_image_csv(experiment_directory):
    """per_image.csvを難易度ごとの画像指標リストで返します。

    data.jsのサイズを抑えるため、キー名は短くしています。
    ビューア側の対応は次のとおりです。

      path: 画像相対パス、gt: GT数、tp/fp/fn: 件数、
      p: Precision、r: Recall、f1: F1、fnr: FN率
    """
    csv_path = experiment_directory / "per_image.csv"
    per_image = {difficulty: [] for difficulty in DIFFICULTIES}

    if not csv_path.exists():
        return per_image

    with open(csv_path, encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            difficulty = row["difficulty"]

            if difficulty not in per_image:
                continue

            per_image[difficulty].append({
                "path": row["relative_path"],
                "cat": row["relative_path"].split("/")[0],
                "gt": int(row["num_ground_truths"]),
                "tp": int(row["tp"]),
                "fp": int(row["fp"]),
                "fn": int(row["fn"]),
                "p": round(float(row["precision"]), 4),
                "r": round(float(row["recall"]), 4),
                "f1": round(float(row["f1"]), 4),
                "fnr": round(float(row["fn_rate"]), 4),
            })

    return per_image


def viewer_relative_path(path):
    """ビューア（viewer/）から見た相対パスへ変換します。"""
    return "../" + path.relative_to(PROJECT_ROOT).as_posix()


def collect_images(experiment_directory):
    """固定プロットと苦手画像のパスを集めます。

    画像はローカルにだけ存在する場合があります。
    ビューア側では、読み込めない画像を非表示にします。
    """
    images = {
        "dashboard": None,
        "pr_curve": None,
        "ranked": {
            difficulty: {ranking: [] for ranking in RANKING_NAMES}
            for difficulty in DIFFICULTIES
        },
        # カテゴリ別に保存された描画済み画像です。
        # 評価スクリプトでSAVE_CATEGORY_IMAGESをTrueにした
        # カテゴリだけ存在します。
        "focus": {},
    }

    for key, file_name in (
        ("dashboard", "dashboard.png"),
        ("pr_curve", "pr_curve.png"),
    ):
        image_path = experiment_directory / file_name

        if image_path.exists():
            images[key] = viewer_relative_path(image_path)

    ranked_root = (
        experiment_directory
        / "visualization"
        / "difficult_images"
        / "ranked"
    )

    for difficulty in DIFFICULTIES:
        for ranking in RANKING_NAMES:
            ranking_directory = ranked_root / difficulty / ranking

            if not ranking_directory.exists():
                continue

            image_paths = sorted(
                path for path in ranking_directory.glob("rank_*.jpg")
            )
            images["ranked"][difficulty][ranking] = [
                viewer_relative_path(path) for path in image_paths
            ]

    focus_root = (
        experiment_directory
        / "visualization"
        / "difficult_images"
        / "focus"
    )

    if focus_root.exists():
        for category_directory in sorted(focus_root.iterdir()):
            if not category_directory.is_dir():
                continue

            category_images = {}

            for difficulty in DIFFICULTIES:
                difficulty_directory = category_directory / difficulty

                if not difficulty_directory.exists():
                    continue

                image_paths = sorted(difficulty_directory.glob("*.jpg"))
                category_images[difficulty] = [
                    viewer_relative_path(path) for path in image_paths
                ]

            if category_images:
                images["focus"][category_directory.name] = category_images

    return images


def load_experiment_directory(experiment_directory):
    """実験フォルダ1件分のデータを束ねます。"""
    experiment = load_experiment_json(experiment_directory)
    experiment["summary"] = load_summary_csv(experiment_directory)
    experiment["category_summary"] = load_category_summary_csv(
        experiment_directory
    )
    experiment["pr_curves"] = load_pr_curve_csv(experiment_directory)
    experiment["per_image"] = load_per_image_csv(experiment_directory)
    experiment["images"] = collect_images(experiment_directory)
    return experiment


def merge_experiments(local_experiment, shared_experiment):
    """ローカル記録を優先し、足りない項目を共有記録で補います。"""
    if local_experiment is None:
        return shared_experiment

    if shared_experiment is None:
        return local_experiment

    merged = dict(shared_experiment)
    merged.update(local_experiment)

    # 空の項目は共有記録側の値を使います。
    for key in ("date", "author", "base_experiment", "notes"):
        if not merged.get(key):
            merged[key] = shared_experiment.get(key, "")

    if not merged.get("changes"):
        merged["changes"] = shared_experiment.get("changes", [])

    if not merged.get("summary"):
        merged["summary"] = shared_experiment.get("summary", {})

    # カテゴリ別要約は共有記録にも含まれるため、
    # ローカルにない場合は共有側の値を使います。
    local_category = merged.get("category_summary") or {}
    if not any(local_category.get(d) for d in DIFFICULTIES):
        merged["category_summary"] = shared_experiment.get(
            "category_summary", {}
        )

    # 固定プロットは、ローカルになければ共有側のものを使います。
    for key in ("dashboard", "pr_curve"):
        if not merged["images"].get(key):
            merged["images"][key] = shared_experiment["images"].get(key)

    return merged


def collect_experiment_directories(root):
    """EXPxxx形式の実験フォルダを番号順に返します。"""
    if not root.exists():
        return {}

    directories = {}

    for path in root.iterdir():
        if path.is_dir() and EXPERIMENT_PATTERN.fullmatch(path.name):
            directories[path.name] = path

    return directories


def main():
    """全実験を読み込み、data.jsを生成します。"""
    local_directories = collect_experiment_directories(RESULTS_ROOT)
    shared_directories = collect_experiment_directories(SHARED_RESULTS_ROOT)
    experiment_names = sorted(
        set(local_directories) | set(shared_directories)
    )

    experiments = []

    for name in experiment_names:
        local_experiment = (
            load_experiment_directory(local_directories[name])
            if name in local_directories
            else None
        )
        shared_experiment = (
            load_experiment_directory(shared_directories[name])
            if name in shared_directories
            else None
        )
        experiments.append(
            merge_experiments(local_experiment, shared_experiment)
        )

    data = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "experiments": experiments,
    }

    VIEWER_ROOT.mkdir(parents=True, exist_ok=True)

    with open(DATA_JS_PATH, "w", encoding="utf-8") as file:
        file.write("// このファイルは tools/build_viewer_data.py の生成物です。\n")
        file.write("// 手で編集しないでください。\n")
        file.write("window.EXPERIMENT_DATA = ")
        json.dump(data, file, ensure_ascii=False)
        file.write(";\n")

    print(f"実験 {len(experiments)} 件を {DATA_JS_PATH} へ書き出しました。")
    print("viewer/index.html をブラウザで開いてください。")


if __name__ == "__main__":
    main()
