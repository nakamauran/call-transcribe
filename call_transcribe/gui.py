"""通話文字起こし — GUI版（tkinter）.

文字起こしは別スレッドで実行し、実行中は実行ボタンを無効にする。

使い方:
  python -m call_transcribe.gui

項目:
  音声ファイル / 出力テキスト（.txt）/ モデル / デバイス
  （自動・CUDA・DirectML・CPU）/ 話者分離あり・なし / 話者数
  HFトークン（一度保存すれば次回から呼び出す）
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from . import __version__
from . import config as config_mod
from . import devices as devices_mod
from .transcribe import DEFAULT_MODEL, run_transcription

VERSION = f"v{__version__}"

MODEL_CHOICES = ["tiny", "base", "small", "medium", "large-v3", "large-v3-turbo"]
DEVICE_CHOICES = ["auto", "cuda", "directml", "cpu"]
DEVICE_DISPLAY = {
    "auto": "自動（CUDA > DirectML > CPU）",
    "cuda": "CUDA (NVIDIA)",
    "directml": "DirectML (AMD・Intel・NVIDIA共通)",
    "cpu": "CPU",
}
DISPLAY_TO_DEVICE = {v: k for k, v in DEVICE_DISPLAY.items()}


class TranscribeApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(f"通話文字起こし {VERSION}")
        self.geometry("720x640")
        self._busy = False
        self._log_lines: list[str] = []
        self.audio_path: str = ""
        self.output_path: str = ""
        self._build_ui()
        self._load_saved()

    # UI 構築
    def _build_ui(self) -> None:
        main = ttk.Frame(self, padding=10)
        main.pack(fill=tk.BOTH, expand=True)

        # 音声ファイル
        ttk.Label(main, text="音声ファイル", font=("", 10, "bold")).pack(anchor=tk.W)
        row = ttk.Frame(main)
        row.pack(fill=tk.X, pady=(2, 6))
        self.audio_var = tk.StringVar()
        ttk.Entry(row, textvariable=self.audio_var).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(row, text="選ぶ", command=self.on_choose_audio, width=6).pack(side=tk.LEFT, padx=(4, 0))

        # 出力テキスト
        ttk.Label(main, text="出力テキスト", font=("", 10, "bold")).pack(anchor=tk.W)
        row2 = ttk.Frame(main)
        row2.pack(fill=tk.X, pady=(2, 6))
        self.output_var = tk.StringVar()
        ttk.Entry(row2, textvariable=self.output_var).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(row2, text="選ぶ", command=self.on_choose_output, width=6).pack(side=tk.LEFT, padx=(4, 0))
        ttk.Label(main, text="出力はテキスト（.txt）です。話者ごとに分けて時刻付きで出ます。").pack(anchor=tk.W)

        # モデル・デバイス
        grid = ttk.Frame(main)
        grid.pack(fill=tk.X, pady=(10, 0))
        ttk.Label(grid, text="モデル", font=("", 10, "bold")).grid(row=0, column=0, sticky=tk.W)
        ttk.Label(grid, text="デバイス", font=("", 10, "bold")).grid(row=0, column=1, sticky=tk.W, padx=(12, 0))
        self.model_var = tk.StringVar(value=DEFAULT_MODEL)
        model_combo = ttk.Combobox(grid, textvariable=self.model_var, state="readonly", width=18)
        model_combo["values"] = MODEL_CHOICES
        model_combo.grid(row=1, column=0, sticky=tk.W)
        self.device_var = tk.StringVar(value=DEVICE_DISPLAY["auto"])
        device_combo = ttk.Combobox(grid, textvariable=self.device_var, state="readonly", width=34)
        device_combo["values"] = [DEVICE_DISPLAY[c] for c in DEVICE_CHOICES]
        device_combo.grid(row=1, column=1, sticky=tk.W, padx=(12, 0))
        ttk.Label(main, text="large-v3 が一番正確です。DirectML は AMD・Intel の GPU でも動きます（CPU より速い）。").pack(anchor=tk.W, pady=(2, 0))

        # 話者分離・話者数
        spk = ttk.Frame(main)
        spk.pack(fill=tk.X, pady=(10, 0))
        self.diarize_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(spk, text="話者分離する", variable=self.diarize_var).pack(side=tk.LEFT)
        ttk.Label(spk, text="話者数").pack(side=tk.LEFT, padx=(16, 2))
        self.speakers_var = tk.IntVar(value=0)
        ttk.Spinbox(spk, from_=0, to=8, textvariable=self.speakers_var, width=5).pack(side=tk.LEFT)
        ttk.Label(spk, text="0=自動、2=2人と分かっている場合").pack(side=tk.LEFT, padx=(6, 0))

        # HFトークン
        ttk.Label(main, text="Hugging Face トークン（話者分離に必要）", font=("", 10, "bold")).pack(anchor=tk.W, pady=(10, 0))
        row3 = ttk.Frame(main)
        row3.pack(fill=tk.X, pady=(2, 2))
        self.token_var = tk.StringVar()
        self.token_entry = ttk.Entry(row3, textvariable=self.token_var, show="*")
        self.token_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(row3, text="保存", command=self.on_save_token, width=6).pack(side=tk.LEFT, padx=(4, 0))
        ttk.Button(row3, text="削除", command=self.on_delete_token, width=6).pack(side=tk.LEFT, padx=(4, 0))
        self.token_status_var = tk.StringVar(value="未保存")
        ttk.Label(main, textvariable=self.token_status_var).pack(anchor=tk.W)
        ttk.Label(main, text="一度保存すれば、次回から自動で呼び出します。トークンはこの PC の設定ファイルにだけ残ります。").pack(anchor=tk.W)

        # 実行ボタン
        btn_row = ttk.Frame(main)
        btn_row.pack(fill=tk.X, pady=(12, 4))
        self.btn_run = ttk.Button(btn_row, text="文字起こしを実行", command=self.on_run)
        self.btn_run.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.btn_open = ttk.Button(btn_row, text="出力テキストを開く", command=self.on_open_output, width=18)
        self.btn_open.pack(side=tk.LEFT, padx=(6, 0))

        # ログ
        ttk.Label(main, text="ログ", font=("", 10, "bold")).pack(anchor=tk.W, pady=(6, 0))
        log_frame = ttk.Frame(main)
        log_frame.pack(fill=tk.BOTH, expand=True)
        self.log_text = tk.Text(log_frame, height=12, state=tk.DISABLED)
        scrollbar = ttk.Scrollbar(log_frame, orient=tk.VERTICAL, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scrollbar.set)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # ステータスバー
        status_bar = ttk.Frame(self)
        status_bar.pack(fill=tk.X, side=tk.BOTTOM)
        self.status_var = tk.StringVar(value="準備完了。音声ファイルを選んでください。")
        ttk.Label(status_bar, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Label(status_bar, textvariable=tk.StringVar(value=VERSION), relief=tk.SUNKEN, anchor=tk.E).pack(side=tk.RIGHT)

    def _load_saved(self) -> None:
        """保存したトークンと前回の設定を読み込む。"""
        settings = config_mod.load_settings()
        if settings.get("model") in MODEL_CHOICES:
            self.model_var.set(str(settings["model"]))
        device = str(settings.get("device", "auto"))
        if device in DEVICE_DISPLAY:
            self.device_var.set(DEVICE_DISPLAY[device])
        try:
            spk = int(settings.get("speakers", 0))
            self.speakers_var.set(max(0, min(8, spk)))
        except (TypeError, ValueError):
            pass
        if isinstance(settings.get("diarize"), bool):
            self.diarize_var.set(bool(settings["diarize"]))

        token, source = config_mod.load_token()
        if token:
            self.token_var.set(token)
            if source == "env":
                self.token_status_var.set("環境変数 HF_TOKEN から読み込みました。")
            else:
                self.token_status_var.set("保存したトークンを読み込みました。")
        else:
            self.token_status_var.set("未保存（話者分離を使う場合はトークンが必要です）。")
        # 使えるデバイスを最初にログへ出す
        avail = devices_mod.available_devices()
        detected = devices_mod.detect_device(avail)
        self.append_log(f"利用可能なデバイス: {sorted(avail)}")
        self.append_log(f"検出されたデバイス: {devices_mod.DEVICE_LABELS.get(detected, detected)}")

    # ログ・状態
    def append_log(self, msg: str) -> None:
        self._log_lines.append(msg)
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, msg + "\n")
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def set_status(self, text: str) -> None:
        self.status_var.set(text)
        self.update_idletasks()

    def set_busy(self, busy: bool) -> None:
        self._busy = busy
        state = tk.DISABLED if busy else tk.NORMAL
        for w in (self.btn_run,):
            try:
                w.configure(state=state)
            except tk.TclError:
                pass

    # ファイル選択
    def on_choose_audio(self) -> None:
        path = filedialog.askopenfilename(
            title="音声ファイルを選んでください",
            filetypes=[
                ("音声", "*.mp3 *.wav *.m4a *.ogg *.flac *.mp4"),
                ("すべて", "*.*"),
            ],
        )
        if not path:
            return
        self.audio_path = path
        self.audio_var.set(path)
        # 出力が未指定なら入力と同じ名前の .txt にする
        if not self.output_var.get().strip():
            self.output_path = str(Path(path).with_suffix(".txt"))
            self.output_var.set(self.output_path)
        self.set_status(f"音声ファイル: {path}")

    def on_choose_output(self) -> None:
        initial = self.output_var.get().strip() or "output.txt"
        path = filedialog.asksaveasfilename(
            title="出力テキストの保存先",
            initialfile=Path(initial).name,
            defaultextension=".txt",
            filetypes=[("テキスト", "*.txt"), ("すべて", "*.*")],
        )
        if path:
            self.output_path = path
            self.output_var.set(path)

    def on_open_output(self) -> None:
        path = self.output_var.get().strip()
        if not path or not Path(path).is_file():
            messagebox.showinfo("出力がありません", "まだ出力テキストがありません。実行してから開いてください。")
            return
        try:
            if sys.platform.startswith("win"):
                os.startfile(path)
            elif sys.platform == "darwin":
                subprocess.run(["open", path], check=False)
            else:
                subprocess.run(["xdg-open", path], check=False)
        except Exception as e:
            messagebox.showerror("開けませんでした", f"{path}\n{e}")

    # トークン保存・削除
    def on_save_token(self) -> None:
        token = self.token_var.get().strip()
        if not token:
            messagebox.showwarning("トークンが空です", "トークンを入力してから保存してください。")
            return
        if not token.startswith("hf_"):
            if not messagebox.askyesno("確認", "トークンが hf_ で始まっていません。このまま保存しますか？"):
                return
        try:
            path = config_mod.save_token(token)
        except Exception as e:
            messagebox.showerror("保存に失敗しました", str(e))
            return
        self.token_status_var.set(f"保存しました: {path}")
        self.set_status("トークンを保存しました。次回から自動で呼び出します。")

    def on_delete_token(self) -> None:
        if not config_mod.has_saved_token():
            messagebox.showinfo("保存なし", "保存したトークンはありません。")
            return
        if not messagebox.askyesno("確認", "保存したトークンを削除しますか？"):
            return
        config_mod.delete_token()
        self.token_var.set("")
        self.token_status_var.set("削除しました。")
        self.set_status("保存したトークンを削除しました。")

    # 実行
    def on_run(self) -> None:
        audio = self.audio_var.get().strip()
        if not audio or not Path(audio).is_file():
            messagebox.showwarning("音声ファイル未選択", "まず音声ファイルを選んでください。")
            return
        output = self.output_var.get().strip() or str(Path(audio).with_suffix(".txt"))
        self.output_path = output
        self.output_var.set(output)
        if self._busy:
            return
        model = self.model_var.get()
        device_display = self.device_var.get()
        device = DISPLAY_TO_DEVICE.get(device_display, "auto")
        speakers = int(self.speakers_var.get())
        speakers_opt = speakers if speakers > 0 else None
        no_diarize = not bool(self.diarize_var.get())
        token = self.token_var.get().strip() or None

        # 前回の設定を保存する（トークン自体は「保存」ボタンでのみ保存）
        try:
            config_mod.save_settings(
                {"model": model, "device": device, "speakers": speakers, "diarize": not no_diarize}
            )
        except Exception:
            pass

        self.set_busy(True)
        self.set_status("文字起こしを実行しています...")
        self.append_log(f"入力: {audio}")
        self.append_log(f"出力: {output}")

        def log_fn(msg: str) -> None:
            self.after(0, lambda m=msg: self.append_log(m))

        def work() -> None:
            try:
                rc = run_transcription(
                    audio_path=Path(audio),
                    output_path=Path(output),
                    model_name=model,
                    device_requested=device,
                    diarize_device_requested="auto",
                    speakers=speakers_opt,
                    no_diarize=no_diarize,
                    hf_token=token,
                    log_fn=log_fn,
                )
                self.after(0, lambda: self._on_done(rc, output))
            except Exception as e:
                msg = str(e)
                tb = traceback.format_exc()
                self.after(0, lambda msg=msg, tb=tb: self._on_error(msg, tb))

        threading.Thread(target=work, daemon=True).start()

    def _on_done(self, rc: int, output: str) -> None:
        self.set_busy(False)
        if rc == 0:
            self.set_status(f"完了: {output}")
            messagebox.showinfo("完了", f"文字起こしが終わりました。\n保存先: {output}")
        else:
            self.set_status("失敗しました。ログを確認してください。")
            messagebox.showerror("失敗しました", "文字起こしに失敗しました。ログを確認してください。")

    def _on_error(self, msg: str, tb: str = "") -> None:
        self.set_busy(False)
        self.append_log(f"エラー: {msg}")
        messagebox.showerror("エラー", f"{msg}\n\n詳細はログを確認してください。")
        self.set_status("エラーが発生しました。")


def main() -> None:
    app = TranscribeApp()
    app.mainloop()


if __name__ == "__main__":
    main()
