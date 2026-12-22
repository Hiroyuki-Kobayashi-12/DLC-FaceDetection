# results（実験台帳・ローカル記録）

このフォルダは、各自の実験結果を記録する**実験台帳**です。
日常の実験は自分の実験Branch（`sandbox/<ユーザー名>`）で行い、
そのBranchの `results/` がその人の台帳になります。

`results/` 配下は、このREADME以外GitHubへ載りません（`.gitignore` で除外）。
みんなで共有する軽量記録は `shared_results/` に置きます。
この型は、来年以降の勉強会や、BERTなど他のテーマでもそのまま使えます。

---

## 1. 考え方：GitHubとローカルの役割分担

実験結果をすべてGitHubへ載せると、画像とモデルで容量が膨らみ、
コミット履歴を掘り返して比較するのも難しくなります。
そこで、置き場所を次のように分けます。

| 置き場所 | 役割 | 置くもの |
|---|---|---|
| `shared_results/`（GitHub） | 共有・記録 | 軽量記録（要約CSV、設定、固定プロット） |
| `results/`（ローカル） | 実体・詳細分析 | 詳細CSV、苦手画像、ONNXモデル、チェックポイント |

- **みんなで見れる**のは `shared_results/` の軽量記録です。
- **個人的に深く分析する**材料は `results/` に残します。
- モデルや画像を共有したいときは、選んでコミットするか、
  GitHub Releasesに置きます。原則として自動では載せません。

---

## 2. フォルダ構成と自動採番

実験は `EXP001`、`EXP002`、…と自動採番されます。
評価スクリプトを実行するたびに、`results/` と `shared_results/` の
両方を見て最大番号の次が採番されるため、番号は重なりません。

```text
results/
├── README.md              ← このファイル（GitHubで見える）
├── model_best.onnx        ← 評価対象モデル（ローカルのみ）
├── EXP001/                ← 実験ごとの全記録（ローカルのみ）
│   ├── experiment.json    ← 実験名・日付・変更点・考察
│   ├── summary.csv        ← 難易度別APなどの要約
│   ├── category_summary.csv ← カテゴリ×難易度別の要約
│   ├── metrics_all.json   ← 評価スクリプトの数値出力
│   ├── pr_curve.csv       ← PR曲線の数値
│   ├── per_image.csv      ← 画像単位の詳細指標
│   ├── dashboard.png      ← 固定プロット：評価ダッシュボード
│   ├── pr_curve.png       ← 固定プロット：PR曲線
│   └── visualization/     ← 苦手画像などの可視化
├── EXP002/
│   └── ...
└── ...
```

軽量記録（`experiment.json`、`summary.csv`、`category_summary.csv`、
`metrics_all.json`、
`pr_curve.csv`、`dashboard.png`、`pr_curve.png`）は、
評価スクリプトが `shared_results/EXPxxx/` へ自動でコピーします。

---

## 3. 実験の記録手順

1. 学習が終わったら、ONNXモデルを `results/model_best.onnx` へ配置します。
2. `tools/onnx_widerface_difficulty_evaluator.py` を実行します。
   新しい `EXPxxx` が自動採番され、全出力が記録されます。
   評価条件（Confidence閾値、IoU閾値など）は実験間でそろえます。
   条件を変えた場合は `experiment.json` に必ず書きます。
3. `results/EXPxxx/experiment.json` に変更点（`changes`）と考察（`notes`）を書き、
   `shared_results/EXPxxx/experiment.json` へも反映します。
4. `shared_results/EXPxxx/` の軽量記録をコミットします。
5. コミットメッセージに実験番号と主要指標を書きます。

### コミットメッセージの例

```text
実験記録: EXP002 AP easy 0.918 / medium 0.899 / hard 0.792
```

実験1回＝1コミットにすると、コミット履歴がそのまま実験ログになります。
Tagを付ける場合は、既存の推奨形式 `exp/<GitHubユーザー名>/<3桁連番>` と
番号をそろえてください。

---

## 4. 各ファイルの内容

### experiment.json

実験の「何を変えたか」と「どうだったか」を残すファイルです。
数値だけ残しても、後から理由が分からなくなります。

```json
{
  "name": "EXP002",
  "date": "2026-12-25",
  "author": "kobayashi",
  "base_experiment": "EXP001",
  "changes": [
    "SPPFをASPPへ置き換え",
    "ランダムクロップを追加（確率0.5、一辺50〜100%）",
    "左右反転を有効化"
  ],
  "training": {
    "epochs": 50,
    "batch_size": 16,
    "optimizer": "AdamW",
    "learning_rate": 0.001
  },
  "evaluation": {
    "metric_confidence_threshold": 0.75,
    "match_iou_threshold": 0.5,
    "nms_iou_threshold": 0.45
  },
  "notes": "小さい顔のRecallが改善。HardのAPが最も伸びた。"
}
```

### summary.csv

難易度ごとに1行の要約です。実験同士の比較はまずこのファイルで行います。

| 列 | 内容 |
|---|---|
| difficulty | easy / medium / hard |
| ap_50 | AP@0.5 |
| precision | 固定閾値でのPrecision |
| recall | 固定閾値でのRecall |
| f1 | F1スコア |
| tp / fp / fn | 件数 |
| num_ground_truths | 対象GT総数 |

### category_summary.csv

カテゴリ（WIDER FACEの場面eventフォルダ）×難易度ごとの要約です。
「どの場面で強いか／弱いか」を比べるために使います。
列はsummary.csvに`category`、`num_images`を加えた形です。
描画済み画像を保存するカテゴリは、評価スクリプトの
`SAVE_CATEGORY_IMAGES`でTrue / Falseを指定します
（数値の記録は設定に関係なく全カテゴリ分が出力されます）。

### per_image.csv（ローカルのみ）

画像単位・難易度単位の指標です。
「どの画像が良くなったか／悪くなったか」の差分分析に使います。
件数が多いためGitHubへは載せません。

### pr_curve.csv

PR曲線の数値です。ビューアで実験同士のPR曲線を重ね描きするために使います。

### 固定プロット

実験ごとに同じ形式で出す図です。形式を固定することで、
実験同士を目で比較できるようになります。

- `dashboard.png`：難易度別スコア、検出件数、PR曲線、数値表をまとめた1枚
- `pr_curve.png`：難易度別PR曲線

---

## 5. 実験比較ビューア（viewer/）

蓄積した実験は、リポジトリ直下の `viewer/` で比較できます。
`viewer/open_viewer.bat` をダブルクリックすると、
データ生成からブラウザ表示まで自動で行います。
詳しくは `viewer/README.md` を参照してください。

---

## 6. 他のテーマへの転用（BERTなど）

この型は顔検出専用ではありません。テーマが変わっても、
変わるのは指標の中身だけです。

- フォルダ構成、EXP自動採番、コミット規約は共通
- `summary.csv` の列だけテーマに合わせる
  （例：BERTならカテゴリ別Accuracy / Precision / Recall / F1）
- `experiment.json` の項目はほぼ共通
- ビューアの骨格（一覧表、推移グラフ、差分表示）は共通

新しいテーマを始めるときは、このREADMEをコピーして
指標の定義だけ書き換えてください。

---

## 7. 注意

- 大容量データ、モデル、秘密情報をGitHubへ登録しないでください。
  `.gitignore` で除外していますが、コミット前に差分確認を習慣にしてください。
- 評価条件を変えた実験は、条件をそろえた実験と直接比較できません。
  条件変更は `experiment.json` に必ず記録してください。
- 数値だけでなく、変更点と考察を残してください。
  「なぜ良くなったか／悪くなったか」が、勉強会の学びになります。
