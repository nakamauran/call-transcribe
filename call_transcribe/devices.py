"""デバイス選択（CPU / CUDA / DirectML）.

- 使えるデバイスは「入っているパッケージ」で決まる。
  CUDA は torch の CUDA 版、DirectML は torch-directml が入って
  いるかどうかで決まる。GPU のメーカー名では決めない。
- 自動検出の順序は CUDA > DirectML > CPU。
- 要求したデバイスが使えなければ CPU に切り替え、その理由を返す。

対応表:
- NVIDIA: CUDA（速い）/ DirectML（CUDA が入らないときの代替）/ CPU
- AMD / Intel: DirectML / CPU
- GPU なし: CPU

注意:
- faster-whisper は DirectML に対応していない。そのため DirectML
  の文字起こしは openai-whisper + torch-directml を使う。
  精度は faster-whisper large-v3 と同等クラスだが、beam / VAD の
  挙動は異なる。DirectML が無ければ CPU の faster-whisper に落ちる。
- torch の CUDA 版は cu121 では古く、Python 3.14 には wheel が無い
  （pip が "from versions: none" で失敗する原因）。CUDA 版は
  requirements-gpu-cuda.txt（cu128）を使うこと。Python は 3.13 推奨。
"""
from __future__ import annotations

DEVICE_CPU = "cpu"
DEVICE_CUDA = "cuda"
DEVICE_DIRECTML = "directml"
DEVICE_AUTO = "auto"
DEVICE_CHOICES = (DEVICE_AUTO, DEVICE_CUDA, DEVICE_DIRECTML, DEVICE_CPU)

DEVICE_LABELS = {
    DEVICE_CPU: "CPU",
    DEVICE_CUDA: "CUDA (NVIDIA)",
    DEVICE_DIRECTML: "DirectML (AMD・Intel・NVIDIA共通)",
    DEVICE_AUTO: "自動",
}


def cuda_available() -> bool:
    """torch の CUDA が使えるかどうか。torch 無しなら False。"""
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def directml_available() -> bool:
    """torch-directml が使えるかどうか。Windows 専用。無ければ False。"""
    try:
        import torch_directml  # type: ignore

        return bool(torch_directml.is_available())
    except Exception:
        return False


def available_devices() -> set[str]:
    """使えるデバイス名の一覧を返す。"""
    out: set[str] = {DEVICE_CPU}
    if cuda_available():
        out.add(DEVICE_CUDA)
    if directml_available():
        out.add(DEVICE_DIRECTML)
    return out


def detect_device(avail: set[str] | None = None) -> str:
    """自動検出する。CUDA > DirectML > CPU。"""
    if avail is None:
        avail = available_devices()
    if DEVICE_CUDA in avail:
        return DEVICE_CUDA
    if DEVICE_DIRECTML in avail:
        return DEVICE_DIRECTML
    return DEVICE_CPU


def resolve_device(requested: str, log=None) -> tuple[str, str | None]:
    """要求されたデバイスを解決する。

    戻り値: (使うデバイス, フォールバック時の注意書き or None)。
    要求が auto なら検出結果を返す。要求したデバイスが使えなければ
    CPU に落とし、理由を注意書きで返す（呼び出し側がログに出す）。
    """
    req = (requested or DEVICE_AUTO).lower()
    if req == DEVICE_CPU:
        return DEVICE_CPU, None
    if req == DEVICE_CUDA:
        if cuda_available():
            return DEVICE_CUDA, None
        return DEVICE_CPU, "CUDA が使えないため CPU で実行します。diagnose.py で原因を確認してください。"
    if req == DEVICE_DIRECTML:
        if directml_available():
            return DEVICE_DIRECTML, None
        return DEVICE_CPU, "DirectML が使えないため CPU で実行します。torch-directml が入っているか確認してください。"
    # auto
    return detect_device(), None


def torch_device_for(device: str):
    """pyannote 用の torch デバイスを返す。

    directml の場合は torch_directml.device() を返す。
    torch-directml が無ければ CPU を返す。
    """
    import torch

    if device == DEVICE_CUDA:
        return torch.device("cuda")
    if device == DEVICE_DIRECTML:
        try:
            import torch_directml  # type: ignore

            return torch_directml.device()
        except Exception:
            return torch.device("cpu")
    return torch.device("cpu")


def describe_devices() -> dict:
    """診断用の情報を返す。diagnose.py と GUI の表示で使う。"""
    import platform
    import sys

    info: dict = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "available": sorted(available_devices()),
        "detected": detect_device(),
        "cuda": cuda_available(),
        "directml": directml_available(),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        try:
            info["torch_cuda_version"] = torch.version.cuda or ""
        except Exception:
            info["torch_cuda_version"] = ""
    except Exception:
        info["torch"] = ""
        info["torch_cuda_version"] = ""
    try:
        import torch_directml  # type: ignore

        info["torch_directml"] = getattr(torch_directml, "__version__", "installed")
    except Exception:
        info["torch_directml"] = ""
    try:
        import faster_whisper  # type: ignore

        info["faster_whisper"] = getattr(faster_whisper, "__version__", "installed")
    except Exception:
        info["faster_whisper"] = ""
    try:
        import whisper  # openai-whisper; DirectML 経路で使う

        info["openai_whisper"] = getattr(whisper, "__version__", "installed")
    except Exception:
        info["openai_whisper"] = ""
    try:
        import pyannote.audio  # type: ignore

        info["pyannote_audio"] = getattr(pyannote.audio, "__version__", "installed")
    except Exception:
        info["pyannote_audio"] = ""
    return info
