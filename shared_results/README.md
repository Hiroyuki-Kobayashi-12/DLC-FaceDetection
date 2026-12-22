# shared_results（共有結果フォルダ）

このフォルダは、実験の**軽量記録をみんなで共有する**ための場所です。
各自の実験Branch（`sandbox/<ユーザー名>`）の中に置き、
そのBranchの実験記録がここに残ります。

詳細な記録（詳細CSV、苦手画像、ONNXモデル）は `results/` に
ローカル保存し、GitHubへは載せません。
実験台帳全体の考え方は `results/README.md` を参照してください。

---

## 構成

実験ごとに `EXP001`、`EXP002`、…のフォルダが作られます。
番号は評価スクリプトが自動採番し、`results/` 側とそろいます。

```text
shared_results/
├── README.md
├── EXP001/
│   ├── experiment.json    ← 実験名・日付・変更点・考察
│   ├── summary.csv        ← 難易度別APなどの要約
│   ├── category_summary.csv ← カテゴリ×難易度別の要約
│   ├── metrics_all.json   ← 評価スクリプトの数値出力
│   ├── pr_curve.csv       ← PR曲線の数値
│   ├── dashboard.png      ← 固定プロット：評価ダッシュボード
│   └── pr_curve.png       ← 固定プロット：PR曲線
├── EXP002/
│   └── ...
└── ...
```

これらは評価スクリプト（`tools/onnx_widerface_difficulty_evaluator.py`）が
`results/EXPxxx/` から自動でコピーします。手で作る必要はありません。

---

## 運用ルール

1. 実験が終わったら、`results/EXPxxx/experiment.json` に
   変更点（`changes`）と考察（`notes`）を書き、
   `shared_results/EXPxxx/experiment.json` へも反映します。
2. `shared_results/EXPxxx/` をコミットします。
   コミットメッセージには実験番号と主要指標を書きます。

   ```text
   実験記録: EXP002 AP easy 0.918 / medium 0.899 / hard 0.792
   ```

3. 実験1回＝1コミットにすると、コミット履歴がそのまま実験ログになります。
4. 他の参加者の結果を見たい場合は、その人のBranchの
   `shared_results/` を確認してください。
   ビューア（`viewer/`）は、取り込んだ共有記録も表示できます。

---

## 載せてよいもの・いけないもの

載せてよいもの：

- 要約CSV、設定JSON、固定プロットなどの軽量記録

載せてはいけないもの：

- ONNXモデル、チェックポイント（PTH）
- 大量の可視化画像、画像単位の詳細CSV
- データセット本体、秘密情報、個人情報

容量が膨らむものは `results/` 側にだけ残してください。
モデルを共有したい場合は、選んでコミットするか
GitHub Releasesに置きます。
