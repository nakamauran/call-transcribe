"""環境診断。GPU が使えないときの切り分け用.

使い方:
  python diagnose.py

Python・torch・CUDA・DirectML・faster-whisper・openai-whisper・
pyannote・ffmpeg の有無と、検出されたデバイスを出す。
GPU が使えない原因はここで分かる（torch が無い / CUDA が見えない /
DirectML が無い / Python のバージョンが合わない、など）。
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from call_transcribe import devices as devices_mod


def main() -> int:
    info = devices_mod.describe_devices()
    print(f"Python: {info['python']}")
    print(f"環境: {info['platform']}")
    print(f"ffmpeg: {shutil.which('ffmpeg') or '見つかりません'}")
    print(f"torch: {info['torch'] or '未インストール'} (CUDA {info['torch_cuda_version'] or '-'})")
    print(f"torch-directml: {info['torch_directml'] or '未インストール'}")
    print(f"faster-whisper: {info['faster_whisper'] or '未インストール'}")
    print(f"openai-whisper: {info['openai_whisper'] or '未インストール'}")
    print(f"pyannote.audio: {info['pyannote_audio'] or '未インストール'}")
    print(f"利用可能なデバイス: {info['available']}")
    print(f"検出されたデバイス: {info['detected']}")
    print(f"CUDA が使える: {info['cuda']}")
    print(f"DirectML が使える: {info['directml']}")
    if info["detected"] == "cpu":
        print("")
        print("GPU が検出されませんでした。確認すること:")
        print("  - CUDA の場合: requirements-gpu-cuda.txt（cu128）で torch を入れたか")
        print("    （cu121 は Python 3.14 には wheel が無く失敗します）")
        print("  - DirectML の場合: requirements-gpu-directml.txt で torch-directml を入れたか")
        print("  - Python は 3.13 推奨です（py --version で確認）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
