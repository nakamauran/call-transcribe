"""DirectML 経路のフォールバックの単体テスト（モデル不要）。"""
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from call_transcribe import transcribe


def test_directml_falls_back_to_faster_whisper_cpu(tmp_path):
    audio = tmp_path / "a.mp3"
    audio.write_bytes(b"dummy")
    with (
        patch.object(
            transcribe, "transcribe_audio_directml", side_effect=ImportError("no torch-directml")
        ) as mock_dml,
        patch.object(
            transcribe, "transcribe_audio_faster_whisper", return_value=[]
        ) as mock_fw,
    ):
        out = transcribe.transcribe_audio(audio, "tiny", "directml", "int8", 5, 0.5)
    assert out == []
    mock_dml.assert_called_once()
    # フォールバックは CPU の faster-whisper
    assert mock_fw.call_args[0][2] == "cpu"


def test_missing_faster_whisper_says_install_not_model(monkeypatch):
    """faster-whisper 未インストール時は、モデル変更ではなく
    venv 有効化 + requirements インストールを指示すること。"""
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    with pytest.raises(RuntimeError, match="インストールされていません"):
        transcribe._import_faster_whisper()


def test_cli_accepts_directml_device():
    parser = transcribe.build_parser()
    args = parser.parse_args(["in.mp3", "--device", "directml", "--diarize-device", "directml"])
    assert args.device == "directml"
    assert args.diarize_device == "directml"


def test_directml_uses_legacy_diarization_model(monkeypatch):
    monkeypatch.setattr(transcribe, "version", lambda _: "3.3.2")
    assert transcribe._diarization_model_name() == "pyannote/speaker-diarization-3.1"


def test_pyannote_four_uses_community_model(monkeypatch):
    monkeypatch.setattr(transcribe, "version", lambda _: "4.1.1")
    assert transcribe._diarization_model_name() == "pyannote/speaker-diarization-community-1"


def test_directml_defaults_diarization_to_cpu(tmp_path, monkeypatch):
    monkeypatch.setattr(transcribe.devices_mod, "cuda_available", lambda: False)
    monkeypatch.setattr(transcribe.devices_mod, "directml_available", lambda: True)
    monkeypatch.setattr(
        transcribe,
        "transcribe_audio",
        lambda *args, **kwargs: [transcribe.Segment(0.0, 1.0, "test")],
    )
    diarization_options = {}

    def fake_diarize(*args, **kwargs):
        diarization_options.update(kwargs)
        return []

    monkeypatch.setattr(transcribe, "diarize_audio", fake_diarize)
    monkeypatch.setattr(transcribe, "write_txt", lambda *args, **kwargs: None)
    result = transcribe.run_transcription(
        audio_path=tmp_path / "input.mp3",
        output_path=tmp_path / "output.txt",
        device_requested="directml",
        log_fn=lambda _: None,
    )

    assert result == 0
    assert diarization_options["device"] == "cpu"


def test_hf_token_priority_cli_over_saved(tmp_path, monkeypatch):
    from call_transcribe import config

    monkeypatch.setattr(config, "config_path", lambda: tmp_path / "config.json")
    monkeypatch.delenv("HF_TOKEN", raising=False)

    config.save_token("hf_saved")
    token, source = transcribe.resolve_hf_token("hf_from_cli")
    assert token == "hf_from_cli"
    assert source == "引数"
    token2, source2 = transcribe.resolve_hf_token(None)
    assert token2 == "hf_saved"
    assert source2 == "保存した設定"
