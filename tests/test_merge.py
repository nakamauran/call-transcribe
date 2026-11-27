"""話者割り当て・出力整形の単体テスト。モデル不要で動く。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from call_transcribe.transcribe import (
    Segment,
    Word,
    assign_speakers,
    format_timestamp,
    utterances_without_diarization,
)


def test_format_timestamp():
    assert format_timestamp(3) == "[00:03]"
    assert format_timestamp(65) == "[01:05]"
    assert format_timestamp(3661) == "[01:01:01]"


def test_assign_speakers_two_speakers():
    segments = [
        Segment(0.0, 2.0, "こんにちは", [Word(0.0, 1.0, "こんにちは")]),
        Segment(2.0, 4.0, "よろしく", [Word(2.0, 3.0, "よろしく")]),
    ]
    turns = [(0.0, 2.0, "SPEAKER_00"), (2.0, 4.0, "SPEAKER_01")]
    out = assign_speakers(segments, turns)
    assert len(out) == 2
    assert out[0].speaker == "話者A"
    assert out[0].text == "こんにちは"
    assert out[1].speaker == "話者B"
    assert out[1].text == "よろしく"


def test_assign_speakers_split_inside_segment():
    # 1セグメント内で話者が変わる場合、単語単位で分ける
    segments = [
        Segment(
            0.0,
            4.0,
            "はいそうです",
            [Word(0.0, 1.0, "はい"), Word(2.0, 3.0, "そうです")],
        )
    ]
    turns = [(0.0, 1.5, "SPEAKER_00"), (1.5, 4.0, "SPEAKER_01")]
    out = assign_speakers(segments, turns)
    assert len(out) == 2
    assert out[0].speaker == "話者A"
    assert out[1].speaker == "話者B"


def test_zero_duration_word_inherits_speaker():
    # Whisper は開始==終了の長さ0の単語を出すことがある（例: 16.02-16.02 'ン'）。
    # その1文字だけ話者Aに戻ってはいけない。
    segments = [
        Segment(
            14.0,
            17.0,
            "ではオンラインにしましょう",
            [
                Word(14.0, 15.0, "では"),
                Word(15.0, 16.02, "オ"),
                Word(16.02, 16.02, "ン"),
                Word(16.02, 17.0, "ラインにしましょう"),
            ],
        )
    ]
    turns = [(0.0, 1.0, "SPEAKER_00"), (13.0, 17.2, "SPEAKER_01")]
    out = assign_speakers(segments, turns)
    assert len(out) == 1
    assert out[0].speaker == "話者B"
    assert out[0].text == "ではオンラインにしましょう"


def test_without_diarization():
    segments = [Segment(0.0, 1.0, "テストです", [])]
    out = utterances_without_diarization(segments)
    assert len(out) == 1
    assert out[0].speaker == "話者A"
