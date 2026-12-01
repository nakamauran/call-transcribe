# call-transcribe セットアップ（DirectML / AMD・Intel）
# ffmpeg が PATH にあることを前提とする（無くても内蔵デコーダで動く）
Set-Location $PSScriptRoot
py -3.12 --version *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[エラー] torch-directml は Python 3.12 までの wheel のため、Python 3.12 が必要です。"
    exit 1
}
py -3.12 -m venv .venv
if ($LASTEXITCODE -ne 0) {
    Write-Host "[エラー] Python 3.12 の仮想環境を作成できませんでした。"
    exit 1
}
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    Write-Host "[エラー] pip の更新に失敗しました。"
    exit 1
}
pip install -r requirements-gpu-directml.txt
if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "[エラー] パッケージのインストールに失敗しました。上のメッセージを確認してください。"
    exit 1
}
Write-Host ""
Write-Host "セットアップ完了。python diagnose.py で環境を確認できます。"
Write-Host "GUI: python -m call_transcribe.gui"
Write-Host "CLI: python -m call_transcribe.transcribe input.mp3 --device directml -o output.txt"
