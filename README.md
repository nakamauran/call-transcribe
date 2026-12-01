# call-transcribe

通話・音声ファイルを**ローカルで**文字起こしするツール。
日本語・テキスト出力・話者分離あり。精度を優先した構成にしている。

音声は外部に送らない。初回にモデルをダウンロードしたあとはオフラインで動く。
GUI 版と CLI 版があり、CUDA / DirectML / CPU で動く。

## 構成

- 文字起こし: faster-whisper `large-v3`（CUDA / CPU。日本語固定、beam_size=5、VAD あり、単語タイムスタンプ付き）
  - DirectML（AMD・Intel）では openai-whisper + torch-directml を使う（faster-whisper が DirectML に非対応のため）
- 話者分離: pyannote.audio 4.x は `speaker-diarization-community-1`、DirectML 用の 3.3.2 は `speaker-diarization-3.1`
- DirectML は文字起こしのみ GPU を使い、話者分離は CPU で実行する（pyannote 4.x と torch-directml は PyTorch 要件が競合するため）
- 出力: 話者ごと・時刻付きのテキスト

```text
[00:03] 話者A: こんにちは、よろしくお願いします。
[00:07] 話者B: こちらこそ、よろしくお願いします。
```

VRAM 4GB 程度の GPU でも動くように、Whisper と話者分離は順番に処理し、間で GPU メモリを解放する。
CUDA での Whisper は既定で `int8_float16`（約3GB）。VRAM に余裕があれば `--compute-type float16` を指定する。

## 動作環境

- Windows 10/11（Linux でも動作する）
- Python 3.13 推奨（3.10〜3.13）
- ffmpeg（推奨。無くても内蔵デコーダで動く）
- ディスク: Whisper large-v3 約3GB + 話者分離モデル約1GB + torch 約2〜3GB
- メモリ: 8GB 以上推奨。large-v3 は CPU だと遅い（10分の通話で数十分かかる場合がある）。

## セットアップ（Windows）

### 1. ffmpeg を入れる

```powershell
winget install Gyan.FFmpeg
```

### 2. GPU に合わせてセットアップする

DirectML 版は現在 Python 3.12 専用です。CUDA / CPU 版は Python 3.13 を推奨します。

| GPU | スクリプト | 内容 |
| --- | --- | --- |
| NVIDIA | `setup-gpu-cuda.bat` | torch (cu128) + faster-whisper + pyannote |
| AMD・Intel（NVIDIA でも可） | `setup-gpu-directml.bat` | Python 3.12、torch-directml + openai-whisper + faster-whisper + pyannote |
| GPU なし | `setup.bat` | torch (CPU) + faster-whisper + pyannote |

```powershell
.\setup-gpu-cuda.bat
.\.venv\Scripts\Activate.ps1
python diagnose.py
```

`.bat` は実行ポリシーを回避して同名の `.ps1` を呼ぶ。

### 3. 話者分離の準備（初回のみ）

話者分離を使う場合だけ必要。

1. https://huggingface.co/join でアカウントを作る
2. CUDA / CPU 版では https://huggingface.co/pyannote/speaker-diarization-community-1、
   DirectML 版では https://huggingface.co/pyannote/speaker-diarization-3.1 の利用条件に同意する
3. https://huggingface.co/settings/tokens で Read トークンを作る
4. トークンを GUI で保存するか、環境変数に入れる

```powershell
$env:HF_TOKEN = "hf_xxxxxxxxxxxxxxxx"
```

同意していない場合は 401 エラーで話者分離が失敗し、話者分離なしで文字起こしだけ続行する。

## 使い方（GUI 版）

```powershell
python -m call_transcribe.gui
```

- 音声ファイル → 出力テキスト → モデル・デバイスを選び、「文字起こしを実行」を押す。
- デバイスの既定は「自動（CUDA > DirectML > CPU）」。
- 話者数: 0 = 自動。人数が分かっている場合は指定すると精度が上がる。
- HF トークンは「保存」で `~/.call-transcribe/config.json` に保存され、次回から読み込まれる。
  **平文で保存される**ため、共有 PC では保存しないこと。「削除」で消せる。

## 使い方（CLI 版）

```powershell
# 基本（話者分離あり、デバイス自動）
python -m call_transcribe.transcribe input.mp3 -o output.txt

# 話者数を指定
python -m call_transcribe.transcribe input.mp3 --speakers 2 -o output.txt

# デバイスを指定
python -m call_transcribe.transcribe input.mp3 --device cuda -o output.txt
python -m call_transcribe.transcribe input.mp3 --device directml -o output.txt

# 話者分離なし（HF トークン不要・速い）
python -m call_transcribe.transcribe input.mp3 --no-diarize -o output.txt

# 軽いモデルで試す
python -m call_transcribe.transcribe input.mp3 --model small --no-diarize -o output.txt

# 発話リストを JSON でも保存
python -m call_transcribe.transcribe input.mp3 --save-json -o output.txt
```

入力は mp3 / wav / m4a / ogg / flac / mp4 など。`-o` を省略すると入力と同じ名前の `.txt` に出力する。

HF トークンの優先順位: `--hf-token` 引数 > `HF_TOKEN` 環境変数 > GUI で保存した設定。

## exe 化（Windows）

```powershell
.\build_exe.ps1                      # CUDA 版（既定）
.\build_exe.ps1 -Provider directml   # DirectML 版
.\build_exe.ps1 -Provider cpu        # CPU 版
```

- `build_exe.bat [cuda|directml|cpu]` でも同じ。
- 出力は `dist\call-transcribe\call-transcribe.exe`。フォルダごと使うこと（exe 単体では動かない）。
- ビルド用の仮想環境は通常 `.venv-build`、DirectML 版は Python 3.12 用の `.venv-build-directml` として別に作る。
- モデルと ffmpeg は同梱しない。モデルは初回起動時にダウンロードされる。
- 署名なしの exe のため、SmartScreen に警告される場合がある。

## 精度を上げるコツ

- 話者数が分かっているなら指定する。
- 雑音の少ない録音を使う。話者分離は2人が同時に話す部分が苦手。
- 固有名詞や専門用語の聞き間違いは残る。重要な箇所は音声と突き合わせて確認する。

## 制限

- 話者ラベル（話者A / 話者B）はファイルごとに振り直す。
- 重なった発話や雑音が多い部分では、話者の割り当てがずれることがある。
- DirectML 経路（openai-whisper）は faster-whisper と VAD・beam の挙動が少し違うため、結果は完全には一致しない。
- DirectML 版の話者分離は旧 `speaker-diarization-3.1` を使い、CPU で実行する。

## トラブルシューティング

- **`No module named 'faster_whisper'`**: 仮想環境が有効化されていないか、requirements が未インストール。
  プロンプトの先頭に `(.venv)` があるか確認し、`python diagnose.py` で状態を見る。
- **`pip install torch` が "from versions: none" で失敗する**: cu121 は Python 3.14 向けの wheel が無い。cu128 を使う。
- **`Cannot install pyannote-audio ... pytorch-metric-learning==3.0.3 ...`**: pytorch-metric-learning 3.x は
  torch>=2.14 を要求する。`requirements-gpu-cuda.txt` では 2.8.1 に固定している。
- **`metadata_errors` で TypeError**: av 14 以降と faster-whisper の組み合わせの問題。av は 13.1.0 に固定している。

## テスト

```powershell
python -m pytest tests/ -v
```

モデルを使わない単体テスト（話者の割り当て・出力整形・デバイス選択・トークン保存・DirectML のフォールバック・requirements の整合性）。
`tests/test-call.mp3` は `tests/test-dialogue.txt` を読み上げた合成音声で、手動での動作確認用。

## ライセンス

MIT License（[LICENSE](LICENSE)）。

使用するモデルはそれぞれのライセンスに従う（Whisper: MIT、pyannote community-1: Hugging Face の利用条件を参照）。

## 変更履歴

- v0.2.5: 話者分離の完了ログに話者ごとの合計秒数を追加。
- v0.2.4: 結果に影響しない警告（torch の triton、pyannote の TF32）を表示しないようにした。
- v0.2.3: exe 化に対応（PyInstaller spec、ビルドスクリプト）。ffmpeg が無い場合は警告のみにした。
- v0.2.2: CUDA 版の依存解決を修正（pytorch-metric-learning を 2.8.1 に固定、`--extra-index-url` に変更）。
- v0.2.1: faster-whisper 未インストール時のエラーメッセージを修正。
- v0.2.0: DirectML 対応、GUI 版、トークン保存、diagnose.py を追加。CUDA 版を cu128 に変更。
- v0.1.1: Whisper のあとに GPU メモリを解放するようにした。
- v0.1.0: 初版。
