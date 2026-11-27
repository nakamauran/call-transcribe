"""話者分離の完了ログのテスト。pyannote を偽物で置き換える。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from call_transcribe import transcribe


class _Turn:
    def __init__(self, start, end):
        self.start = start
        self.end = end


class _FakeAnnotation:
    def __init__(self, turns):
        self._turns = turns

    def itertracks(self, yield_label=False):
        for start, end, speaker in self._turns:
            yield _Turn(start, end), None, speaker


class _FakePipeline:
    def __init__(self, turns):
        self._turns = turns
        self.called_with = None

    def to(self, device):
        return self

    def __call__(self, audio_path, **kwargs):
        self.called_with = kwargs
        return _FakeAnnotation(self._turns)


def _run_diarize(monkeypatch, turns, num_speakers=None):
    pipeline = _FakePipeline(turns)
    monkeypatch.setattr(transcribe, "_load_diarization_pipeline", lambda token: pipeline)
    monkeypatch.setattr(transcribe.devices_mod, "torch_device_for", lambda device: "cpu")
    messages: list[str] = []
    monkeypatch.setattr(transcribe, "log", lambda msg: messages.append(msg))
    result = transcribe.diarize_audio(
        Path("dummy.mp3"), hf_token=None, num_speakers=num_speakers,
        min_speakers=None, max_speakers=None, device="cpu",
    )
    return result, messages, pipeline


def test_completion_log_shows_per_speaker_seconds(monkeypatch):
    turns = [(0.0, 10.0, "SPEAKER_00"), (10.0, 25.0, "SPEAKER_01"), (25.0, 30.0, "SPEAKER_00")]
    result, messages, _ = _run_diarize(monkeypatch, turns)
    assert len(result) == 3
    completion = [m for m in messages if m.startswith("話者分離完了")]
    assert len(completion) == 1
    assert "3区間" in completion[0]
    assert "話者数 2" in completion[0]
    assert "SPEAKER_00: 15.0秒" in completion[0]
    assert "SPEAKER_01: 15.0秒" in completion[0]


def test_num_speakers_is_passed_to_pipeline(monkeypatch):
    turns = [(0.0, 10.0, "SPEAKER_00"), (10.0, 20.0, "SPEAKER_01")]
    _, _, pipeline = _run_diarize(monkeypatch, turns, num_speakers=2)
    assert pipeline.called_with == {"num_speakers": 2}
