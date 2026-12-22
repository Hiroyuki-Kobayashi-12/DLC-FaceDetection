# tools（評価・分析スクリプト）

ローカルでモデルを評価し、実験台帳へ記録するためのスクリプト置き場です。
全参加者が共通条件で数値を比較できるよう、評価スクリプトは共通の基準として使います。

実験台帳の考え方は `results/README.md` と
`shared_results/README.md` を参照してください。

---

## スクリプト一覧

### onnx_widerface_difficulty_evaluator.py

WIDER FACE ValidationをONNXモデルで推論し、
Easy / Medium / Hardごとに数値評価、全体ダッシュボード、
苦手画像ランキングを出力する共通評価スクリプトです。

使い方：

1. 学習済みモデルを `results/model_best.onnx` へ配置します。
2. WIDER FACEのvalデータを `data/widerface_pytorch_json/val` へ配置します。
3. スクリプトを実行します。

```text
python tools/onnx_widerface_difficulty_evaluator.py
```

実行するたびに `EXP001`、`EXP002`、…と自動採番され、
全出力が `results/EXPxxx/` へ記録されます。
軽量記録は `shared_results/EXPxxx/` へも自動でコピーされます。

主な出力：

- `summary.csv`：難易度別APなどの要約
- `category_summary.csv`：カテゴリ（場面）×難易度別のAPなどの要約
- `per_image.csv`：画像単位の詳細指標（ローカルのみ）
- `pr_curve.csv`：PR曲線の数値
- `experiment.json`：実験記録の雛形（変更点と考察は後から手で書く）
- `dashboard.png` / `pr_curve.png`：固定プロット
- `visualization/`：苦手画像ランキングなど（ローカルのみ）

設定変更はスクリプト冒頭のSettings部分だけを編集してください。
評価条件（Confidence閾値、IoU閾値など）を変えた場合は、
他の実験との比較可能性を確認し、`experiment.json` に記録してください。

### build_viewer_data.py

実験台帳の記録（`results/EXPxxx/` と `shared_results/EXPxxx/`）を束ねて、
実験比較ビューア（`viewer/`）が読み込む `viewer/data.js` を生成します。

```text
python tools/build_viewer_data.py
```

通常は `viewer/open_viewer.bat` が自動で実行します。
詳しくは `viewer/README.md` を参照してください。

### test_experiment_ledger.py

実験台帳まわりの固定テストです。
評価スクリプトとビューア生成スクリプトを変更したときに、
出力形式が壊れていないかを確認します。
ONNXモデルや実データは不要で、ダミーデータだけで動きます。

```text
python tools/test_experiment_ledger.py
```

確認内容：

1. EXP自動採番（`results/` と `shared_results/` の両方を見る）
2. `summary.csv` / `category_summary.csv` / `per_image.csv` / `pr_curve.csv` の形式
3. `experiment.json` 雛形の作成と上書き防止
4. `shared_results/` への軽量記録コピー
5. `build_viewer_data.py` のマージと `data.js` 生成

---

## 運用ルール

- 共通評価スクリプトの指標の意味や判定方法を変更する場合は、
  他の実験との比較可能性を必ず確認してください。
- スクリプトを変更したら、固定テストを実行してください。
- 新しい分析スクリプトを追加した場合は、このREADMEにも追記してください。
