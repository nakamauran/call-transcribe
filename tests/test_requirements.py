"""requirements ファイルの回帰テスト.

- cu128 には torch 2.11.0 までしか無く、pytorch-metric-learning 3.0.3
  （torch>=2.14.0 要求）と組めないため、2.8.1 に固定する。
- --index-url だけだと PyPI が見えなくなり pyannote-audio が見つからない
  ため、CUDA インデックスは --extra-index-url で足し、torch は CUDA 版を
  明示的に固定する。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REQ_CUDA = Path(__file__).resolve().parents[1] / "requirements-gpu-cuda.txt"
REQ_DIRECTML = Path(__file__).resolve().parents[1] / "requirements-gpu-directml.txt"


def test_cuda_requirements_pin_metric_learning():
    text = REQ_CUDA.read_text(encoding="utf-8")
    assert "pytorch-metric-learning==2.8.1" in text


def test_cuda_requirements_use_extra_index_not_index_only():
    lines = [
        line.strip()
        for line in REQ_CUDA.read_text(encoding="utf-8").splitlines()
    ]
    assert "https://download.pytorch.org/whl/cu128" in " ".join(lines)
    assert not any(line.startswith("--index-url") for line in lines), (
        "--index-url だけだと PyPI が見えなくなるため --extra-index-url を使うこと"
    )
    assert any(line.startswith("--extra-index-url") for line in lines)


def test_cuda_requirements_pin_torch_to_cu128_build():
    text = REQ_CUDA.read_text(encoding="utf-8")
    assert "torch==2.11.0+cu128" in text
    assert "torchaudio==2.11.0+cu128" in text


def test_directml_requirements_use_compatible_versions():
    text = REQ_DIRECTML.read_text(encoding="utf-8")
    assert "torch==2.4.1" in text
    assert "torchaudio==2.4.1" in text
    assert "pyannote.audio==3.3.2" in text
    assert "torch-directml==0.2.5.dev240914" in text
    assert "--extra-index-url https://pypi.org/simple" in text


def test_directml_setup_uses_python_312():
    setup = REQ_DIRECTML.parent / "setup-gpu-directml.ps1"
    text = setup.read_text(encoding="utf-8-sig")
    assert "py -3.12 -m venv .venv" in text
