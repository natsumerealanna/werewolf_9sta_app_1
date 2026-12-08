@echo off
chcp 65001 > nul
cd /d "%~dp0"

echo ========================================================
echo  9スタ厳密確率計算ツールを起動しています...
echo  - 準備が完了するとブラウザが自動で開きます
echo  - 終了するときはこのウィンドウを閉じるか Ctrl+C を押してください
echo ========================================================
echo.

where uv > nul 2>&1
if errorlevel 1 (
    echo [エラー] uv コマンドが見つかりませんでした。
    echo uv をインストールして PATH を通してから再度実行してください。
    echo.
    pause
    exit /b 1
)

uv run streamlit run app.py
if errorlevel 1 (
    echo.
    echo [エラー] アプリの起動または実行中にエラーが発生しました。
    echo 上記のエラーメッセージを確認してください。
    echo.
    pause
    exit /b 1
)
