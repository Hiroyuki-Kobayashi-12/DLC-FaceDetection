# kaggle_line（学習コード）

Kaggleで実行する学習コードを、処理ごとのセルファイルに分けて配置します。
Notebook（`kaggle.ipynb`）がこのフォルダをファイル名順に実行します。
学習コードの正本はここで管理し、Notebook内へ重複して保持しません。

---

## セル構成

| ファイル | 役割 |
|---|---|
| `cell_01_config.py` | 設定値（定数）のみ。関数・クラス・処理は書かない |
| `cell_02_model_create.py` | モデル作成。モデルごとに独立したクラスで定義する |
| `cell_03_augmentation_create.py` | Data Augmentation。Config配列の順に適用する |
| `cell_04_dataset_create.py` | DatasetとDataLoaderの作成 |
| `cell_05_loss_create.py` | Loss計算。モデルごとに独立したクラスで定義する |
| `cell_06_optimizer_create.py` | Optimizer作成（汎用部品） |
| `cell_07_scheduler_create.py` | Learning Rate Scheduler作成（汎用部品） |
| `cell_08_train_one_epoch.py` | 1エポックの学習（汎用関数） |
| `cell_09_validate_one_epoch.py` | 1エポックのValidation（汎用関数） |
| `cell_10_history_visualize.py` | 学習履歴の記録とグラフ出力（汎用関数） |
| `cell_11_model_export.py` | チェックポイント保存とONNX出力 |
| `cell_12_main.py` | 部品を接続して学習を実行するMain |

各セルの冒頭には、役割・設計ルール・受け取るもの・渡すものを
ヘッダーコメントとして書いています。変更前に必ず読んでください。

---

## 設計の型

来年以降の勉強会や他のテーマでも使えるよう、次の型で作っています。

- **テーマ依存**（テーマごとに書き換える）：
  `cell_01`（設定）、`cell_02`（モデル）、`cell_04`（Dataset）、`cell_05`（Loss）
- **共通部品**（そのまま流用できる）：
  `cell_06`〜`cell_12`（Optimizer、Scheduler、学習、Validation、
  履歴、保存、Main）。ただし `cell_11` のONNX出力はモデル系列ごとの
  専用クラスを持つため、新しいモデルでは専用クラスを追加します。
- モデルとLossは、共通の親クラスやFactoryを作らず、
  モデルごとに独立したクラスで定義します。
  入出力の形式だけをそろえ、モデル固有の処理を
  学習・Validation側へ漏らさないことがルールです。
- 実験条件の変更は、原則として `cell_01_config.py` の定数だけで行います。

---

## 運用ルール

1. 日常の実験は、自分の実験Branch（`sandbox/<ユーザー名>`）内で行います。
2. Kaggleで使うコードは、事前にCommit・Pushします。
   Kaggle上だけにコード変更を残さないでください。
3. ファイル名順に実行するため、実行順が分かる名前
   （`cell_01_*.py`、`cell_02_*.py`、…）を使ってください。
4. バックアップファイル（`cell_04_loss_create_old.py` など）を
   このフォルダへ置かないでください。過去のコードはGit履歴から確認します。
5. コメントは「何をするか＋なぜ」を書きます。
   勉強会用コードとして、読んで学べる状態を保ってください。

---

## 学習後

学習が完了したら、ONNXモデルをローカルの `results/model_best.onnx` へ取得し、
`tools/onnx_widerface_difficulty_evaluator.py` で評価してください。
実験記録の残し方は `results/README.md` を参照してください。
