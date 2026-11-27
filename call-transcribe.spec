# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 用 spec: 通話文字起こしを Windows exe 化する。

使い方: build_exe.bat をダブルクリックするか、PowerShell で
    .\\build_exe.ps1 [-Provider cuda|directml|cpu]
を実行する。手動なら pyinstaller call-transcribe.spec。

出来上がりは onedir 形式: dist\\call-transcribe\\call-transcribe.exe と
同じフォルダ内の DLL・データ一式。exe だけコピーしても動かない。
onedir の理由: torch だけで数GBになるため、onefile にすると起動の
たびに全展開して数分かかる。onedir なら展開不要で起動が速い。
onefile にしたい場合は、下部の EXE の exclude_binaries を False にし、
COLLECT を削除すること。

Whisper large-v3（約3GB）・話者分離モデル（約1GB）は同梱しない。
初回起動時に Hugging Face のキャッシュへダウンロードされる。

exe に入るのは、ビルドした venv に入っているものだけ。
CUDA 版の exe を作るには CUDA 版の venv で、
DirectML 版は DirectML 版の venv でビルドすること。
"""

from PyInstaller.utils.hooks import collect_all

import importlib.util
import os
from pathlib import Path

datas = []
binaries = []
hiddenimports = [
    # アプリ本体
    "call_transcribe",
    "call_transcribe.transcribe",
    "call_transcribe.gui",
    "call_transcribe.devices",
    "call_transcribe.config",
    # 文字起こし
    "faster_whisper",
    "ctranslate2",
    "av",
    # DirectML 経路（DirectML 版の venv に入っている場合のみ使われる）
    "whisper",
    "torch_directml",
    # torch まわり
    "torch",
    "torchaudio",
    "torchcodec",
    # 話者分離
    "pyannote.audio",
    "pyannote.core",
    "pyannote.database",
    "pyannote.pipeline",
    "pyannote.metrics",
    "lightning",
    "lightning.pytorch",
    "lightning.fabric",
    "pytorch_lightning",
    "torchmetrics",
    "torch_audiomentations",
    "einops",
    "julius",
    "asteroid_filterbanks",
    # その他
    "numpy",
    "scipy",
    "sklearn",
    "matplotlib",
    "huggingface_hub",
    "safetensors",
    "tqdm",
    "requests",
    "filelock",
    "packaging",
    "yaml",
    "tkinter",
]

# 動的ロードされる .pyd/.dll・データファイルをまとめて回収する。
# フックだけでは ctranslate2 / av / torchcodec / sklearn のバイナリが
# 拾いきれないため。pyannote.audio は名前空間サブパッケージのため
# collect_all には入れず、hiddenimports で回収する。
for _pkg in ("ctranslate2", "av", "torchcodec", "sklearn", "scipy", "lightning", "torchmetrics"):
    try:
        _datas, _binaries, _hidden = collect_all(_pkg)
    except Exception as _exc:  # noqa: BLE001
        print(f"[警告] {_pkg} の回収に失敗しました（未インストールの可能性）: {_exc}")
        continue
    datas += _datas
    binaries += _binaries
    hiddenimports += _hidden

# CUDA 実行時 DLL（cublas / cudart / cuDNN など）は site-packages/nvidia/ 以下にあり、
# torch のフックでは回収されないため binaries に追加する。
def _collect_nvidia_dlls(locations=None):
    """site-packages/nvidia/ 以下の実行時 DLL を集める。

    「bin」を含むパス配下の *.dll を集める（CUDA 12 の
    nvidia/<component>/bin/ だけでなく、CUDA 13 の
    nvidia/cu<major>/bin/<arch>/ も拾うため）。無ければ空リストを返す。
    """
    if locations is None:
        try:
            _nv_spec = importlib.util.find_spec("nvidia")
            locations = getattr(_nv_spec, "submodule_search_locations", None)
        except Exception:
            locations = None
    dlls = []
    if not locations:
        return dlls
    for _base in locations:
        if not os.path.isdir(_base):
            continue
        for _root, _dirs, _files in os.walk(_base):
            if "bin" not in Path(_root).parts:
                continue
            for _name in _files:
                if _name.lower().endswith(".dll"):
                    dlls.append((os.path.join(_root, _name), "."))
    return dlls


def _is_torch_cuda_build():
    """torch の CUDA 版が入っているか（警告を出すかの判定用）。"""
    try:
        import torch

        return bool(torch.version.cuda)
    except Exception:
        return False


try:
    _nvidia_dlls = _collect_nvidia_dlls()
    if _nvidia_dlls:
        binaries += _nvidia_dlls
        print(f"[情報] nvidia 実行時 DLL を {len(_nvidia_dlls)} 件同梱します")
    elif _is_torch_cuda_build():
        print(
            "[警告] torch の CUDA 版が入っているのに nvidia 実行時 DLL が"
            "見つかりません。exe で CUDA が使えず CPU に落ちる可能性があります。"
            "requirements-gpu-cuda.txt でインストールし直してください。"
        )
except Exception as _exc:  # noqa: BLE001
    print(f"[警告] nvidia 実行時 DLL の解決に失敗しました: {_exc}")

a = Analysis(
    ["app.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["pytest", "sphinx"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="call-transcribe",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    # UPX は無効化: torch / ctranslate2 の DLL を壊すことがあるため。
    upx=False,
    # GUI アプリなのでコンソールは出さない。
    console=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="call-transcribe",
)
