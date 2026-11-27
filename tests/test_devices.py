"""デバイス選択の単体テスト。GPU が無くても動く（モックで検証）。"""
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from call_transcribe import devices


def test_detect_cuda_first():
    assert devices.detect_device({"cpu", "cuda", "directml"}) == "cuda"


def test_detect_directml_second():
    assert devices.detect_device({"cpu", "directml"}) == "directml"


def test_detect_cpu_only():
    assert devices.detect_device({"cpu"}) == "cpu"


def test_resolve_cpu_is_stable():
    dev, note = devices.resolve_device("cpu")
    assert dev == "cpu"
    assert note is None


def test_resolve_cuda_falls_back_to_cpu_with_note():
    with patch.object(devices, "cuda_available", return_value=False):
        dev, note = devices.resolve_device("cuda")
    assert dev == "cpu"
    assert note is not None


def test_resolve_directml_falls_back_to_cpu_with_note():
    with patch.object(devices, "directml_available", return_value=False):
        dev, note = devices.resolve_device("directml")
    assert dev == "cpu"
    assert note is not None


def test_resolve_auto_uses_detection():
    with (
        patch.object(devices, "cuda_available", return_value=False),
        patch.object(devices, "directml_available", return_value=True),
    ):
        dev, note = devices.resolve_device("auto")
    assert dev == "directml"
    assert note is None
