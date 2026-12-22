# data（評価用データ）

ローカル評価で使用する画像、JSONアノテーション、評価用情報を配置します。
このフォルダの中身は、このREADMEと `.gitkeep` 以外GitHubへ載りません
（`.gitignore` で除外）。

---

## 構成

```text
data/
├── README.md
├── .gitkeep
└── widerface_pytorch_json/
    └── val/
        ├── image/    ← WIDER FACE Validation画像
        └── anno/     ← 画像ごとのJSONアノテーション
```

評価スクリプト（`tools/onnx_widerface_difficulty_evaluator.py`）は、
この構成を前提にデータを読み込みます。
パスを変更する場合は、スクリプト冒頭のSettingsも合わせてください。

---

## アノテーションの形式

画像1枚につきJSONファイル1件です。
評価スクリプトが使う主な項目は次のとおりです。

- `image.relative_path`：`image/` からの相対パス
- `faces[].bbox.xyxy`：顔のbbox（元画像ピクセル座標、左上・右下）
- `faces[].levels`：この顔が含まれる難易度の一覧
  （例：`["easy", "medium", "hard"]` は全難易度の対象）
- `faces[].valid_bbox`：学習・評価に使えるbboxかどうか
  （`false` の顔はIGNORE領域として扱われます）
- `faces[].face_index`：顔の番号

---

## 注意

- WIDER FACE画像本体などの大容量データは、原則としてGitHubへ登録しません。
- データの入手先と配置方法は、勉強会の運用に従ってください。
- 評価条件をそろえるため、参加者間で同じデータを使うことが前提です。
  データを変更した場合は、`experiment.json` に記録してください。
