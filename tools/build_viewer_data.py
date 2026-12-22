# tools/build_viewer_data.py
# ============================================================
# 実験台帳（results/experiments/）の記録を束ねて、
# 実験比較ビューア（results/viewer/）が読み込むdata.jsを生成します。
#
# 使い方:
#   python tools/build_viewer_data.py
#   その後、results/viewer/index.htmlをブラウザで開きます。
#
# なぜdata.js方式なのか:
#   ブラウザのセキュリティ制約により、HTMLからCSVファイルを
#   直接読み込む方式は、ファイルをダブルクリックで開いた場合
#   （file://）に動きません。
#   JavaScriptファイルとして読み込む方式なら、サーバーなしで開けます。
#   CSV自体は記録・再利用用にそのまま残します。
#
# 読み込むもの（実験フォルダごと）:
#   experiment.json  実験名・日付・変更点・考察
#   summary.csv      難易度別APなどの要約
#   pr_curve.csv     PR曲線の数値
#   per_image.csv    画像単位の詳細指標（あれば）
#   dashboard.png / pr_curve.png  固定プロット（あれば）
#   visualization/difficult_images/ranked/  苦手画像（あれば）
#
# data.jsは生成物なので、GitHubへは載せません（.gitignoreで除外）。
# 実験を追加したら、このスクリプトを再実行してください。
# ============================================================

from datetime import datetime
from pathlib import Path
import csv
import json


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_ROOT = PROJECT_ROOT / "results" / "experiments"
VIEWER_ROOT = PROJECT_ROOT / "results" / "viewer"
DATA_JS_PATH = VIEWER_ROOT / "data.js"

DIFFICULTIES = ("easy", "medium", "hard")
RANKING_NAMES = ("fn_rate", "fn_count", "fp_count")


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
    experiment.setdefault("date", experiment_directory.name[:10])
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
    """ビューア（results/viewer/）から見た相対パスへ変換します。"""
    return "../" + path.relative_to(PROJECT_ROOT / "results").as_posix()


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

    return images


def load_experiment(experiment_directory):
    """実験フォルダ1件分のデータを束ねます。"""
    experiment = load_experiment_json(experiment_directory)
    experiment["summary"] = load_summary_csv(experiment_directory)
    experiment["pr_curves"] = load_pr_curve_csv(experiment_directory)
    experiment["per_image"] = load_per_image_csv(experiment_directory)
    experiment["images"] = collect_images(experiment_directory)
    return experiment


def main():
    """全実験を読み込み、data.jsを生成します。"""
    experiments = []

    if EXPERIMENTS_ROOT.exists():
        experiment_directories = sorted(
            path for path in EXPERIMENTS_ROOT.iterdir() if path.is_dir()
        )
        experiments = [
            load_experiment(path) for path in experiment_directories
        ]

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
    print("results/viewer/index.html をブラウザで開いてください。")


if __name__ == "__main__":
    main()
