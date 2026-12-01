"""通話・音声ファイルをローカルで正確に文字起こしするCLI.

構成（精度最優先・ローカル完結）:
  文字起こし: faster-whisper large-v3（CUDA / CPU）、
              openai-whisper + torch-directml（DirectML / AMD・Intel用）、
              言語=ja、beam_size=5、VADあり（faster-whisperのみ）、
              単語タイムスタンプ付き、condition_on_previous_text=False
  話者分離:   pyannote.audio community-1（pyannote/speaker-diarization-community-1）
              初回のみ Hugging Face で利用条件への同意と Read トークンが必要。
              VRAM 4GB 程度の GPU では Whisper と話者分離を同時に載せられない
              ため、Whisper → メモリ解放 → 話者分離 の順に処理する。

デバイス:
  自動検出は CUDA > DirectML > CPU。入っているパッケージで決まる。
  faster-whisper は DirectML に対応していないため、DirectML の
  文字起こしは openai-whisper + torch-directml を使う。
  要求したデバイスが使えなければ CPU にフォールバックして理由を出す。

使い方:
  python -m call_transcribe.transcribe meeting.mp3 -o meeting.txt
  python -m call_transcribe.transcribe meeting.mp3 --speakers 2
  python -m call_transcribe.transcribe meeting.mp3 --no-diarize
  python -m call_transcribe.transcribe meeting.mp3 --model large-v3 --device cuda
  python -m call_transcribe.transcribe meeting.mp3 --device directml
  python -m call_transcribe.gui  # GUI版

出力（テキストのみ）:
  [00:03] 話者A: こんにちは、よろしくお願いします。
  [00:07] 話者B: こちらこそ、よろしくお願いします。
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import shutil
import sys
import time
import traceback
import warnings
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path

# 結果に影響しない警告を抑える。torch / pyannote の import より先に設定する。
# - torch の triton 警告（flop counting 用。logging で出る）
# - pyannote の TF32 警告（再現性のために TF32 を切っている旨。warnings で出る）
logging.getLogger("torch.utils.flop_counter").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message=".*TensorFloat-32.*")
warnings.filterwarnings("ignore", message=".*triton.*")

from . import __version__
from . import config as config_mod
from . import devices as devices_mod

DEFAULT_MODEL = "large-v3"
DEFAULT_DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"
LEGACY_DIARIZATION_MODEL = "pyannote/speaker-diarization-3.1"

# 同じ話者でもこの秒数以上あいたら段落を分ける
SAME_SPEAKER_GAP_SEC = 1.5


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _default_log(msg: str) -> None:
    # 呼び出し時に log を引くため、テストで transcribe.log を差し替えても効く
    log(msg)


def format_timestamp(seconds: float) -> str:
    """秒 -> [MM:SS] / [HH:MM:SS]。テキスト出力用の時刻表示。"""
    total = max(0, int(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"[{h:02d}:{m:02d}:{s:02d}]"
    return f"[{m:02d}:{s:02d}]"


@dataclass
class Word:
    start: float
    end: float
    text: str
    speaker: str = ""


@dataclass
class Segment:
    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)


@dataclass
class Utterance:
    start: float
    end: float
    speaker: str
    text: str


def resolve_compute_type(device: str, requested: str) -> str:
    """精度最優先かつ VRAM 4GB でも動く既定値を返す（faster-whisper用）。

    - cuda + float16: large-v3 は約5GB必要で、VRAM 4GB の GPU では OOM しやすい。
      そのため既定は int8_float16（約3GB・精度低下はごく小さい）。
      VRAM に余裕がある PC では --compute-type float16 を指定する。
    - cpu: int8（float32 より速く、精度低下は小さい）。
    - directml: faster-whisper を使わないため未使用（openai-whisper は fp32）。
    """
    requested = (requested or "auto").lower()
    if requested != "auto":
        return requested
    if device == "cuda":
        return "int8_float16"
    return "int8"


def _free_gpu_memory() -> None:
    """Whisper 後に VRAM / メモリを明け渡す。4GB 環境では必須。"""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _import_faster_whisper():
    """faster-whisper を読み込む。無ければ対処法を含めて RuntimeError を出す。"""
    try:
        from faster_whisper import WhisperModel

        return WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper がインストールされていません。"
            "仮想環境を有効化してから `pip install -r requirements-gpu-cuda.txt`"
            "（NVIDIA）か `pip install -r requirements.txt`（CPU）を実行してください。"
            "プロンプトの先頭に (.venv) が無ければ、仮想環境が有効化されていません。"
        ) from exc


def transcribe_audio_faster_whisper(
    audio_path: Path,
    model_name: str,
    device: str,
    compute_type: str,
    beam_size: int,
    vad_threshold: float,
    log_fn=None,
) -> list[Segment]:
    """faster-whisper で文字起こしする（CUDA / CPU用）。単語タイムスタンプ付き。"""
    log = log_fn or _default_log
    WhisperModel = _import_faster_whisper()

    log(f"文字起こしモデルを読み込みます: faster-whisper {model_name} (device={device}, compute_type={compute_type})")
    model = WhisperModel(model_name, device=device, compute_type=compute_type)

    try:
        log("文字起こし中...")
        segments_iter, info = model.transcribe(
            str(audio_path),
            language="ja",
            beam_size=beam_size,
            best_of=beam_size,
            temperature=0.0,
            vad_filter=True,
            vad_parameters={
                "threshold": vad_threshold,
                "min_silence_duration_ms": 500,
                "speech_pad_ms": 400,
            },
            word_timestamps=True,
            condition_on_previous_text=False,
            compression_ratio_threshold=2.4,
            log_prob_threshold=-1.0,
            no_speech_threshold=0.6,
        )
        log(f"検出言語: {info.language} (確率 {info.language_probability:.2f}) / 長さ {info.duration:.1f}秒")

        segments: list[Segment] = []
        for seg in segments_iter:
            words: list[Word] = []
            for w in (seg.words or []):
                words.append(Word(start=float(w.start), end=float(w.end), text=w.word))
            segments.append(
                Segment(
                    start=float(seg.start),
                    end=float(seg.end),
                    text=seg.text.strip(),
                    words=words,
                )
            )
            log(f"  {format_timestamp(seg.start)} {seg.text.strip()}")
        return segments
    finally:
        del model
        _free_gpu_memory()


def transcribe_audio_directml(
    audio_path: Path,
    model_name: str,
    beam_size: int,
    log_fn=None,
) -> list[Segment]:
    """openai-whisper + torch-directml で文字起こしする（AMD・Intel用）.

    faster-whisper は DirectML に対応していないための代替経路。
    fp16 は DirectML で不安定なため fp32 で動かす。
    """
    log = log_fn or _default_log
    import torch_directml  # type: ignore
    import whisper

    dml_device = torch_directml.device()
    log(f"文字起こしモデルを読み込みます: openai-whisper {model_name} (device=DirectML)")
    model = whisper.load_model(model_name, device=dml_device)
    try:
        log("文字起こし中...（DirectML）")
        result = model.transcribe(
            str(audio_path),
            language="ja",
            word_timestamps=True,
            fp16=False,
            verbose=False,
            beam_size=beam_size,
            best_of=beam_size,
            temperature=0.0,
            condition_on_previous_text=False,
            compression_ratio_threshold=2.4,
            logprob_threshold=-1.0,
            no_speech_threshold=0.6,
        )
        segments: list[Segment] = []
        for seg in result.get("segments", []):
            words: list[Word] = []
            for w in (seg.get("words") or []):
                words.append(Word(start=float(w["start"]), end=float(w["end"]), text=str(w["word"])))
            segments.append(
                Segment(
                    start=float(seg["start"]),
                    end=float(seg["end"]),
                    text=str(seg["text"]).strip(),
                    words=words,
                )
            )
            log(f"  {format_timestamp(float(seg['start']))} {str(seg['text']).strip()}")
        return segments
    finally:
        del model
        _free_gpu_memory()


def transcribe_audio(
    audio_path: Path,
    model_name: str,
    device: str,
    compute_type: str,
    beam_size: int,
    vad_threshold: float,
    log_fn=None,
) -> list[Segment]:
    """デバイスに応じて文字起こしの経路を選ぶ。

    directml は openai-whisper + torch-directml を試し、使えなければ
    CPU の faster-whisper に切り替えて、その旨をログに出す。
    """
    log = log_fn or _default_log
    if device == devices_mod.DEVICE_DIRECTML:
        try:
            return transcribe_audio_directml(audio_path, model_name, beam_size, log_fn=log_fn)
        except ImportError as exc:
            log(f"警告: DirectML 用の openai-whisper / torch-directml がありません ({exc})。CPU の faster-whisper に切り替えます。")
        except Exception as exc:
            log(f"警告: DirectML での文字起こしに失敗しました ({exc})。CPU の faster-whisper に切り替えます。")
        return transcribe_audio_faster_whisper(
            audio_path, model_name, "cpu", "int8", beam_size, vad_threshold, log_fn=log_fn
        )
    return transcribe_audio_faster_whisper(
        audio_path, model_name, device, compute_type, beam_size, vad_threshold, log_fn=log_fn
    )


def _load_diarization_pipeline(hf_token: str | None):
    """インストール済み pyannote に対応する話者分離モデルを読み込む。"""
    from pyannote.audio import Pipeline

    model_name = _diarization_model_name()
    kwargs: dict = {}
    if hf_token:
        kwargs["token"] = hf_token
    try:
        return Pipeline.from_pretrained(model_name, **kwargs)
    except TypeError:
        # 古い pyannote は use_auth_token を使う
        kwargs.pop("token", None)
        if hf_token:
            kwargs["use_auth_token"] = hf_token
        return Pipeline.from_pretrained(model_name, **kwargs)


def _diarization_model_name() -> str:
    """pyannote 4 は community-1、DirectML 互換の 3.x は legacy 3.1 を使う。"""
    major = int(version("pyannote-audio").split(".", 1)[0])
    return DEFAULT_DIARIZATION_MODEL if major >= 4 else LEGACY_DIARIZATION_MODEL


def diarize_audio(
    audio_path: Path,
    hf_token: str | None,
    num_speakers: int | None,
    min_speakers: int | None,
    max_speakers: int | None,
    device: str = "cpu",
    log_fn=None,
) -> list[tuple[float, float, str]]:
    """話者分離する。[(開始秒, 終了秒, 話者ラベル)] を返す。device は cpu / cuda / directml。"""
    log = log_fn or _default_log
    log(f"話者分離モデルを読み込みます: {_diarization_model_name()} (device={device})")
    pipeline = _load_diarization_pipeline(hf_token)
    try:
        torch_device = devices_mod.torch_device_for(device)
        pipeline.to(torch_device)
    except Exception as exc:
        log(f"警告: 話者分離を {device} に送れませんでした ({exc})。CPU で続行します。")
        import torch

        pipeline.to(torch.device("cpu"))

    kwargs: dict = {}
    if num_speakers is not None:
        kwargs["num_speakers"] = num_speakers
    else:
        if min_speakers is not None:
            kwargs["min_speakers"] = min_speakers
        if max_speakers is not None:
            kwargs["max_speakers"] = max_speakers

    log("話者分離中...（長い音声では数分かかります）")
    diarization = pipeline(str(audio_path), **kwargs)

    turns: list[tuple[float, float, str]] = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        turns.append((float(turn.start), float(turn.end), str(speaker)))
    turns.sort(key=lambda t: t[0])
    # 話者ごとの合計秒数も出す（自動判定で1人しか見つからない場合の確認用）
    durations: dict[str, float] = {}
    for t_start, t_end, speaker in turns:
        durations[speaker] = durations.get(speaker, 0.0) + (t_end - t_start)
    detail = "、".join(f"{sp}: {durations[sp]:.1f}秒" for sp in sorted(durations))
    log(f"話者分離完了: {len(turns)}区間 / 話者数 {len(durations)}（{detail}）")
    return turns


def speaker_for_span(
    start: float, end: float, turns: list[tuple[float, float, str]]
) -> str:
    """区間と最も重なる話者を返す。重なりが無ければ ''。

    Whisper の単語タイムスタンプには開始==終了の長さ0の単語がある
    （例: 16.02-16.02 'ン'）。その場合は中点が含まれる区間を見る。
    """
    best_speaker = ""
    best_overlap = 0.0
    for t_start, t_end, speaker in turns:
        overlap = max(0.0, min(end, t_end) - max(start, t_start))
        if overlap > best_overlap:
            best_overlap = overlap
            best_speaker = speaker
    if best_speaker:
        return best_speaker
    # 長さ0の単語や隙間の単語: 中点を含む区間を探す
    mid = (start + end) / 2.0
    for t_start, t_end, speaker in turns:
        if t_start <= mid < t_end:
            return speaker
    return ""


def assign_speakers(
    segments: list[Segment], turns: list[tuple[float, float, str]]
) -> list[Utterance]:
    """単語ごとに話者を割り当て、同じ話者の連続を1発話にまとめる。"""
    # 話者ラベルを SPEAKER_00 -> 話者A, SPEAKER_01 -> 話者B ... に変換
    labels = sorted(set(t[2] for t in turns))
    label_map = {label: f"話者{chr(ord('A') + i)}" for i, label in enumerate(labels)}

    # 単語ごとに話者を付ける。決まらない単語は "" にしておき、あとで前後の話者で補う
    flat: list[Word] = []
    for seg in segments:
        if seg.words:
            for w in seg.words:
                sp = speaker_for_span(w.start, w.end, turns)
                flat.append(Word(w.start, w.end, w.text, label_map.get(sp, "")))
        elif seg.text:
            sp = speaker_for_span(seg.start, seg.end, turns)
            flat.append(Word(seg.start, seg.end, seg.text, label_map.get(sp, "")))

    if not flat:
        return []

    # 空の話者を補う: 前の単語の話者を優先、無ければ後の単語の話者
    last_known = ""
    for w in flat:
        if w.speaker:
            last_known = w.speaker
        elif last_known:
            w.speaker = last_known
    next_known = ""
    for w in reversed(flat):
        if w.speaker:
            next_known = w.speaker
        elif next_known:
            w.speaker = next_known
    for w in flat:
        if not w.speaker:
            w.speaker = "話者A"

    utterances: list[Utterance] = []
    cur_speaker = flat[0].speaker
    cur_start = flat[0].start
    cur_end = flat[0].end
    cur_text = flat[0].text

    for w in flat[1:]:
        gap = w.start - cur_end
        if w.speaker == cur_speaker and gap <= SAME_SPEAKER_GAP_SEC:
            cur_text += w.text
            cur_end = w.end
        else:
            utterances.append(
                Utterance(cur_start, cur_end, cur_speaker, cur_text.strip())
            )
            cur_speaker = w.speaker
            cur_start = w.start
            cur_end = w.end
            cur_text = w.text
    utterances.append(Utterance(cur_start, cur_end, cur_speaker, cur_text.strip()))
    return [u for u in utterances if u.text]


def utterances_without_diarization(segments: list[Segment]) -> list[Utterance]:
    """話者分離なしの場合。セグメントをそのまま話者Aとして出す。"""
    out: list[Utterance] = []
    for seg in segments:
        if seg.text:
            out.append(Utterance(seg.start, seg.end, "話者A", seg.text))
    return out


def resolve_hf_token(cli_token: str | None) -> tuple[str | None, str]:
    """HFトークンを解決する。優先順位: 引数 > 環境変数 > 保存した設定。"""
    if cli_token:
        return cli_token, "引数"
    token, source = config_mod.load_token()
    if source == "env":
        return token, "環境変数"
    if source == "saved":
        return token, "保存した設定"
    return None, "未設定"


def write_txt(
    output_path: Path,
    utterances: list[Utterance],
    audio_path: Path,
    model_name: str,
    diarized: bool,
    num_speakers: int | None,
    device: str = "",
    log_fn=None,
) -> None:
    log = log_fn or _default_log
    speakers = sorted(set(u.speaker for u in utterances))
    lines: list[str] = []
    lines.append("# 文字起こし結果")
    lines.append(f"# ファイル: {audio_path.name}")
    lines.append(f"# モデル: {model_name} / 言語: 日本語")
    if device:
        lines.append(f"# デバイス: {devices_mod.DEVICE_LABELS.get(device, device)}")
    lines.append(f"# 話者分離: {'あり' if diarized else 'なし'}")
    if diarized:
        lines.append(f"# 話者数: {len(speakers)} ({'、'.join(speakers)})")
    lines.append("")
    for u in utterances:
        lines.append(f"{format_timestamp(u.start)} {u.speaker}: {u.text}")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"テキストを保存しました: {output_path}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="通話・音声ファイルをローカルで文字起こしする（日本語・話者分離あり・精度最優先）。"
    )
    p.add_argument("input", type=Path, help="音声ファイル（mp3 / wav / m4a / ogg / flac / mp4 など）")
    p.add_argument("-o", "--output", type=Path, default=None, help="出力テキスト。既定は <入力名>.txt")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"Whisperモデル。既定は {DEFAULT_MODEL}（精度最優先）")
    p.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda", "directml"],
        help="文字起こしのデバイス。既定は auto（CUDA > DirectML > CPU）",
    )
    p.add_argument(
        "--compute-type",
        default="auto",
        help="精度/速度の型。既定は auto（cuda=int8_float16, cpu=int8）。VRAMに余裕があれば float16 を指定。",
    )
    p.add_argument("--beam-size", type=int, default=5, help="ビーム幅。既定は 5（精度優先）")
    p.add_argument("--vad-threshold", type=float, default=0.5, help="VADのしきい値。既定は 0.5")
    p.add_argument("--speakers", type=int, default=None, help="話者数が分かっている場合に指定（例: 2）。精度が上がる。")
    p.add_argument("--min-speakers", type=int, default=None, help="話者数の下限")
    p.add_argument("--max-speakers", type=int, default=None, help="話者数の上限")
    p.add_argument("--no-diarize", action="store_true", help="話者分離をしない（HFトークン不要・速い）")
    p.add_argument(
        "--diarize-device",
        default="auto",
        choices=["auto", "cpu", "cuda", "directml"],
        help="話者分離のデバイス。既定は auto（DirectML 文字起こし時は CPU）",
    )
    p.add_argument(
        "--hf-token",
        default=None,
        help="Hugging Face Readトークン。未指定なら HF_TOKEN 環境変数、次に保存した設定を見る。",
    )
    p.add_argument("--save-json", action="store_true", help="発話リストを .json でも保存する")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def run_transcription(
    audio_path: Path,
    output_path: Path,
    model_name: str = DEFAULT_MODEL,
    device_requested: str = "auto",
    diarize_device_requested: str = "auto",
    compute_type: str = "auto",
    beam_size: int = 5,
    vad_threshold: float = 0.5,
    speakers: int | None = None,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
    no_diarize: bool = False,
    hf_token: str | None = None,
    save_json: bool = False,
    log_fn=None,
) -> int:
    """CLI / GUI 共通の実行本体。0=成功、1=失敗。"""
    _log = log_fn or log
    avail = devices_mod.available_devices()
    _log(f"利用可能なデバイス: {sorted(avail)}")
    device, note = devices_mod.resolve_device(device_requested, log=_log)
    if note:
        _log(f"注意: {note}")
    _log(f"使うデバイス: {devices_mod.DEVICE_LABELS.get(device, device)}")
    if diarize_device_requested == "auto":
        # DirectML は Whisper 用。pyannote の DirectML 対応は不完全なため CPU を使う。
        diarize_device = (
            devices_mod.DEVICE_CPU
            if device == devices_mod.DEVICE_DIRECTML
            else device
        )
    else:
        diarize_device, dnote = devices_mod.resolve_device(diarize_device_requested, log=_log)
        if dnote:
            _log(f"注意（話者分離）: {dnote}")
    compute = resolve_compute_type(device, compute_type)
    _log(f"入力: {audio_path} / 出力: {output_path}")
    _log(f"設定: model={model_name} device={device} diarize_device={diarize_device} compute_type={compute} beam_size={beam_size}")

    started = time.time()
    try:
        segments = transcribe_audio(
            audio_path, model_name, device, compute, beam_size, vad_threshold, log_fn=log_fn
        )
    except Exception as exc:
        print(f"エラー: 文字起こしに失敗しました: {exc}", file=sys.stderr)
        traceback.print_exc()
        if "インストールされていません" in str(exc):
            # 未インストールの場合、モデルやデバイスを変えても直らない
            print("ヒント: python diagnose.py で入っているものを確認してください。", file=sys.stderr)
        else:
            print("ヒント: --model small で軽いモデルを試すか、--device cpu を試してください。", file=sys.stderr)
            print("ヒント2: python diagnose.py で使えるデバイスを確認してください。", file=sys.stderr)
        return 1

    if not segments or not any(s.text for s in segments):
        print("警告: 文字起こし結果が空でした。音声に発話が含まれているか確認してください。", file=sys.stderr)
        output_path.write_text("# 文字起こし結果\n# （発話が検出されませんでした）\n", encoding="utf-8")
        return 0

    diarized = False
    utterances: list[Utterance]
    if no_diarize:
        _log("話者分離なし（--no-diarize）で出力します。")
        utterances = utterances_without_diarization(segments)
    else:
        token, source = resolve_hf_token(hf_token)
        _log(f"HFトークン: {source}から読み込み")
        try:
            turns = diarize_audio(
                audio_path, token, speakers, min_speakers, max_speakers,
                device=diarize_device, log_fn=log_fn,
            )
            utterances = assign_speakers(segments, turns)
            diarized = True
        except Exception as exc:
            _log(f"警告: 話者分離に失敗しました ({exc})。話者分離なしで続行します。")
            _log("ヒント: Hugging Face で pyannote/speaker-diarization-community-1 の利用条件に同意し、")
            _log("       Readトークンを HF_TOKEN 環境変数か --hf-token で渡してください。")
            utterances = utterances_without_diarization(segments)

    write_txt(output_path, utterances, audio_path, model_name, diarized, speakers, device=device, log_fn=log_fn)

    if save_json:
        json_path = output_path.with_suffix(".json")
        data = {
            "file": audio_path.name,
            "model": model_name,
            "device": device,
            "diarized": diarized,
            "utterances": [
                {"start": u.start, "end": u.end, "speaker": u.speaker, "text": u.text}
                for u in utterances
            ],
        }
        json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        _log(f"JSONを保存しました: {json_path}")

    elapsed = time.time() - started
    _log(f"完了: {len(utterances)}発話 / {elapsed:.1f}秒")
    return 0


def check_ffmpeg(log_fn=None) -> bool:
    """ffmpeg バイナリの有無を返す。

    音声の読み込みは PyAV・torchcodec の内蔵デコーダで行うため、
    ffmpeg が無くても警告だけ出して続行する。
    """
    if shutil.which("ffmpeg") is None:
        (log_fn or log)("警告: ffmpeg が見つかりません。内蔵のデコーダで続行します。")
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    audio_path: Path = args.input
    if not audio_path.exists():
        print(f"エラー: 音声ファイルが見つかりません: {audio_path}", file=sys.stderr)
        return 1

    check_ffmpeg()

    output_path: Path = args.output or audio_path.with_suffix(".txt")
    return run_transcription(
        audio_path=audio_path,
        output_path=output_path,
        model_name=args.model,
        device_requested=args.device,
        diarize_device_requested=args.diarize_device,
        compute_type=args.compute_type,
        beam_size=args.beam_size,
        vad_threshold=args.vad_threshold,
        speakers=args.speakers,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
        no_diarize=args.no_diarize,
        hf_token=args.hf_token,
        save_json=args.save_json,
    )


if __name__ == "__main__":
    raise SystemExit(main())
