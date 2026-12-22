# tools/test_experiment_ledger.py
# ============================================================
# 実験台帳まわりの固定テストです。
#
# 評価スクリプトとビューア生成スクリプトを変更したときに、
# 出力形式が壊れていないかを確認します。
# ONNXモデルや実データは不要で、ダミーデータだけで動きます。
#
# 使い方:
#   python tools/test_experiment_ledger.py
#
# 確認内容:
#   1. EXP自動採番（results/とshared_results/の両方を見る）
#   2. summary.csv / category_summary.csv / per_image.csv /
#      pr_curve.csv の形式
#   3. experiment.json雛形の作成と上書き防止
#   4. shared_results/への軽量記録コピー
#   5. build_viewer_data.pyのマージとdata.js生成
# ============================================================

from pathlib import Path
import csv
import importlib.util
import json
import sys
import tempfile
import types


TOOLS_ROOT = Path(__file__).resolve().parent


def load_module(name, file_name):
    """tools/内のスクリプトをモジュールとして読み込みます。"""
    spec = importlib.util.spec_from_file_location(
        name, TOOLS_ROOT / file_name
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def install_stubs():
    """評価スクリプトの重い依存をスタブへ置き換えます。

    このテストは出力形式の確認が目的のため、
    ONNX推論や進捗表示は不要です。
    """
    sys.modules.setdefault("onnxruntime", types.ModuleType("onnxruntime"))

    tqdm_module = types.ModuleType("tqdm")
    tqdm_module.tqdm = lambda items, **kwargs: items
    sys.modules.setdefault("tqdm", tqdm_module)


def check(condition, message):
    """条件を満たさない場合は、理由を表示して失敗させます。"""
    if not condition:
        raise AssertionError(message)
    print(f"  OK: {message}")


def test_evaluator_ledger(evaluator, work_root):
    """評価スクリプトの実験台帳出力を確認します。"""
    print("[1] EXP自動採番")
    results_root = work_root / "results"
    shared_root = work_root / "shared_results"
    (results_root / "EXP001").mkdir(parents=True)
    (shared_root / "EXP003").mkdir(parents=True)
    evaluator.RESULTS_ROOT = results_root
    evaluator.SHARED_RESULTS_ROOT = shared_root
    check(
        evaluator.next_experiment_name() == "EXP004",
        "両フォルダの最大番号の次を採番する",
    )

    print("[2] 台帳出力の形式")
    experiment_root = results_root / "EXP004"
    shared_experiment_root = shared_root / "EXP004"
    visualization_root = experiment_root / "visualization"
    visualization_root.mkdir(parents=True)
    (visualization_root / "evaluation_dashboard.png").write_bytes(b"png")
    (visualization_root / "precision_recall_by_difficulty.png").write_bytes(
        b"png"
    )

    evaluator.EXPERIMENT_NAME = "EXP004"
    evaluator.EXPERIMENT_NOTE = "固定テスト"
    evaluator.EXPERIMENT_ROOT = experiment_root
    evaluator.SHARED_EXPERIMENT_ROOT = shared_experiment_root
    evaluator.VISUALIZATION_ROOT = visualization_root
    evaluator.SUMMARY_CSV_PATH = experiment_root / "summary.csv"
    evaluator.PER_IMAGE_CSV_PATH = experiment_root / "per_image.csv"
    evaluator.CATEGORY_SUMMARY_CSV_PATH = (
        experiment_root / "category_summary.csv"
    )
    evaluator.PR_CURVE_CSV_PATH = experiment_root / "pr_curve.csv"
    evaluator.EXPERIMENT_JSON_PATH = experiment_root / "experiment.json"
    (experiment_root / "metrics_all.json").write_text(
        "{}", encoding="utf-8"
    )

    metrics_all = {
        difficulty: {
            "ap_50": 0.9,
            "precision": 0.8,
            "recall": 0.7,
            "f1": 0.75,
            "tp": 10,
            "fp": 2,
            "fn": 3,
            "num_ground_truths": 13,
        }
        for difficulty in evaluator.DIFFICULTIES
    }
    curves = {
        difficulty: {"recall": [0.0, 0.5, 1.0],
                     "precision": [0.99, 0.85, 0.4]}
        for difficulty in evaluator.DIFFICULTIES
    }

    class FakeResult:
        """画像単位結果のダミーです。"""

        def __init__(self, relative_path):
            self.relative_path = relative_path
            # カテゴリ別集計（evaluate_difficulty_results）用です。
            self.target_ground_truths = [object()] * 5
            match = types.SimpleNamespace(status="TP", score=0.9)
            self.prediction_matches = [match] * 4
            self.metrics = {
                "num_ground_truths": 5,
                "tp": 4,
                "fp": 1,
                "fn": 1,
                "ignored_predictions": 0,
                "precision": 0.8,
                "recall": 0.8,
                "f1": 0.8,
                "fn_rate": 0.2,
                "mean_tp_iou": 0.75,
                "mean_tp_confidence": 0.9,
            }

    image_results = {
        difficulty: [FakeResult("0--Parade/a.jpg")]
        for difficulty in evaluator.DIFFICULTIES
    }

    evaluator.save_experiment_ledger(metrics_all, curves, image_results)

    with open(experiment_root / "summary.csv", encoding="utf-8") as file:
        summary_rows = list(csv.DictReader(file))
    check(len(summary_rows) == 3, "summary.csvは難易度ごとに1行")
    check(summary_rows[0]["ap_50"] == "0.9", "summary.csvのAP値")

    with open(experiment_root / "per_image.csv", encoding="utf-8") as file:
        per_image_rows = list(csv.DictReader(file))
    check(len(per_image_rows) == 3, "per_image.csvは画像×難易度")
    check(
        per_image_rows[0]["relative_path"] == "0--Parade/a.jpg",
        "per_image.csvの画像パス",
    )

    with open(
        experiment_root / "category_summary.csv", encoding="utf-8"
    ) as file:
        category_rows = list(csv.DictReader(file))
    check(
        len(category_rows) == 3,
        "category_summary.csvは難易度×カテゴリ",
    )
    check(
        category_rows[0]["category"] == "0--Parade",
        "category_summary.csvのカテゴリ名",
    )

    with open(experiment_root / "pr_curve.csv", encoding="utf-8") as file:
        pr_rows = list(csv.DictReader(file))
    check(len(pr_rows) == 9, "pr_curve.csvは難易度×点数")

    print("[3] experiment.json雛形")
    with open(experiment_root / "experiment.json", encoding="utf-8") as file:
        experiment = json.load(file)
    check(experiment["name"] == "EXP004", "実験名が入る")
    check(experiment["notes"] == "固定テスト", "メモが入る")

    experiment["notes"] = "書き換えた考察"
    with open(
        experiment_root / "experiment.json", "w", encoding="utf-8"
    ) as file:
        json.dump(experiment, file, ensure_ascii=False)
    evaluator.save_experiment_json()
    with open(experiment_root / "experiment.json", encoding="utf-8") as file:
        check(
            json.load(file)["notes"] == "書き換えた考察",
            "既存のexperiment.jsonを上書きしない",
        )

    print("[4] shared_resultsへのコピー")
    for file_name in (
        "experiment.json",
        "summary.csv",
        "category_summary.csv",
        "metrics_all.json",
        "pr_curve.csv",
        "dashboard.png",
        "pr_curve.png",
    ):
        check(
            (shared_experiment_root / file_name).exists(),
            f"{file_name}が共有フォルダへコピーされる",
        )
    check(
        not (shared_experiment_root / "per_image.csv").exists(),
        "per_image.csvは共有フォルダへコピーされない",
    )


def test_build_viewer_data(builder, work_root):
    """ビューア用data.js生成とマージを確認します。"""
    print("[5] data.js生成とマージ")
    builder.PROJECT_ROOT = work_root
    builder.RESULTS_ROOT = work_root / "results"
    builder.SHARED_RESULTS_ROOT = work_root / "shared_results"
    builder.VIEWER_ROOT = work_root / "viewer"
    builder.DATA_JS_PATH = builder.VIEWER_ROOT / "data.js"

    # 共有フォルダにだけある実験を追加します。
    shared_only = work_root / "shared_results" / "EXP005"
    shared_only.mkdir(parents=True)
    (shared_only / "summary.csv").write_text(
        "difficulty,ap_50,precision,recall,f1,tp,fp,fn,num_ground_truths\n"
        "easy,0.92,0.88,0.84,0.86,100,10,20,120\n",
        encoding="utf-8",
    )

    builder.main()

    data_js = builder.DATA_JS_PATH.read_text(encoding="utf-8")
    check(data_js.startswith("//"), "data.jsに生成物の注記がある")
    data = json.loads(
        data_js.split("window.EXPERIMENT_DATA = ", 1)[1].rstrip(";\n")
    )
    names = [experiment["name"] for experiment in data["experiments"]]
    check("EXP004" in names, "ローカル実験が含まれる")
    check("EXP005" in names, "共有のみの実験も含まれる")

    exp004 = next(
        experiment
        for experiment in data["experiments"]
        if experiment["name"] == "EXP004"
    )
    check(
        exp004["summary"]["hard"]["ap_50"] == 0.9,
        "summaryが読み込まれる",
    )
    check(
        len(exp004["per_image"]["hard"]) == 1,
        "per_imageが読み込まれる",
    )
    check(
        exp004["per_image"]["hard"][0]["cat"] == "0--Parade",
        "per_imageにカテゴリが付く",
    )
    check(
        "0--Parade" in exp004["category_summary"]["hard"],
        "category_summaryが読み込まれる",
    )
    check(
        exp004["images"]["dashboard"]
        == "../results/EXP004/dashboard.png",
        "固定プロットの相対パスが正しい",
    )


def main():
    """固定テストを実行します。"""
    install_stubs()
    evaluator = load_module(
        "evaluator", "onnx_widerface_difficulty_evaluator.py"
    )
    builder = load_module("builder", "build_viewer_data.py")

    with tempfile.TemporaryDirectory() as temporary_directory:
        work_root = Path(temporary_directory)
        test_evaluator_ledger(evaluator, work_root)
        test_build_viewer_data(builder, work_root)

    print("固定テスト: すべて成功しました。")


if __name__ == "__main__":
    main()
