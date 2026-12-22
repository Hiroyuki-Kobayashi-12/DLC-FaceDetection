@echo off
chcp 65001 >nul
rem ============================================================
rem 実験比較ビューア起動用バッチファイル
rem
rem ダブルクリックすると、data.jsを生成してから
rem ブラウザでviewer/index.htmlを開きます。
rem Pythonが必要です（pyランチャー、なければpythonを使います）。
rem ============================================================

rem このバッチファイルのあるフォルダ（viewer/）へ移動します。
cd /d "%~dp0"

rem リポジトリのルートは1つ上のフォルダです。
set "REPO_ROOT=%~dp0.."

echo 実験データを生成しています...
where py >nul 2>nul
if %errorlevel%==0 (
    py "%REPO_ROOT%\tools\build_viewer_data.py"
) else (
    python "%REPO_ROOT%\tools\build_viewer_data.py"
)

if %errorlevel% neq 0 (
    echo.
    echo データ生成に失敗しました。Pythonが使えるか確認してください。
    echo サンプルデータのままビューアを開きます。
    echo.
    pause
)

echo ブラウザでビューアを開きます...
start "" "%~dp0index.html"
