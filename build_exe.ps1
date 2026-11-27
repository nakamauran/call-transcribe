# call-transcribe の exe ビルド
# 使い方: .\build_exe.ps1 [-Provider cuda|directml|cpu]（既定は cuda）
# 出力: dist\call-transcribe\call-transcribe.exe（フォルダごと使うこと）

param(
    [string]$Provider = ""
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Stop-WithError([string]$msg) {
    Write-Host "[エラー] $msg"
    Read-Host "Enter キーで終了します"
    exit 1
}

$validProviders = @("cpu", "cuda", "directml")
if ($Provider -ne "") {
    $Provider = $Provider.ToLower()
    if ($validProviders -notcontains $Provider) {
        Stop-WithError "プロバイダの指定が正しくありません: $Provider（cuda / directml / cpu）"
    }
} else {
    $Provider = "cuda"
}
Write-Host "プロバイダ: $Provider"

# Python を探す（3.13 を優先）
$candidates = @(
    @{ Cmd = "py"; Args = @("-3.13") },
    @{ Cmd = "py"; Args = @("-3.14") },
    @{ Cmd = "py"; Args = @("-3.12") },
    @{ Cmd = "py"; Args = @("-3.11") },
    @{ Cmd = "py"; Args = @("-3.10") },
    @{ Cmd = "python"; Args = @() },
    @{ Cmd = "py"; Args = @() }
)
$py = $null
$pyArgs = @()
foreach ($c in $candidates) {
    try {
        $ver = & $c.Cmd @($c.Args) --version 2>$null
        if ($ver -match "^Python 3\.(\d+)\.(\d+)") {
            $minor = [int]$Matches[1]
            if ($minor -ge 10 -and $minor -le 14) {
                $py = $c.Cmd
                $pyArgs = $c.Args
                Write-Host "Python: $ver"
                break
            }
        }
    } catch { }
}
if (-not $py) {
    Stop-WithError "Python 3.10〜3.14 が見つかりません。https://www.python.org/ から Python 3.13 をインストールしてください。"
}

if (-not (Test-Path ".venv-build")) {
    Write-Host "仮想環境 .venv-build を作成しています..."
    & $py @pyArgs -m venv .venv-build
}
& ".\.venv-build\Scripts\Activate.ps1"

python -m pip install --upgrade pip
$reqFile = switch ($Provider) {
    "cuda" { "requirements-gpu-cuda.txt" }
    "directml" { "requirements-gpu-directml.txt" }
    default { "requirements.txt" }
}
Write-Host "依存パッケージをインストールしています（$reqFile）..."
pip install -r $reqFile
if ($LASTEXITCODE -ne 0) { Stop-WithError "依存パッケージのインストールに失敗しました。" }
pip install pyinstaller pyinstaller-hooks-contrib
if ($LASTEXITCODE -ne 0) { Stop-WithError "PyInstaller のインストールに失敗しました。" }

foreach ($d in @("build", "dist")) {
    $p = Join-Path $PSScriptRoot $d
    if (Test-Path $p) { Remove-Item -Recurse -Force $p }
}

Write-Host "ビルドを開始します（10分以上かかる場合があります）..."
pyinstaller --clean call-transcribe.spec
if ($LASTEXITCODE -ne 0) { Stop-WithError "ビルドに失敗しました。" }

Write-Host ""
Write-Host "完了: $PWD\dist\call-transcribe\call-transcribe.exe"
Write-Host "dist\call-transcribe フォルダごとコピーして使ってください（exe 単体では動きません）。"
Write-Host "初回起動時に Whisper large-v3（約3GB）と話者分離モデル（約1GB）をダウンロードします。"
Read-Host "Enter キーで終了します"
