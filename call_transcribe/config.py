"""設定の保存・読み込み（HFトークンの永続化を含む）.

- トークンの優先順位: --hf-token 引数 > HF_TOKEN 環境変数 > 保存した設定
- 保存先: ~/.call-transcribe/config.json
  （Windows なら C:\\Users\\<名前>\\.call-transcribe\\config.json）
- トークンは平文で保存する（ローカルの自分の PC 専用）。
  共有 PC では使わないこと。削除ボタンで消せる。
- デバイス・モデル・話者数などの前回の設定も同じファイルに残す。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

CONFIG_DIR_NAME = ".call-transcribe"
CONFIG_FILE_NAME = "config.json"


def config_path() -> Path:
    return Path.home() / CONFIG_DIR_NAME / CONFIG_FILE_NAME


def _read_config() -> dict:
    try:
        data = json.loads(config_path().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_config(data: dict) -> Path:
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except Exception:
        pass
    return path


def load_token() -> tuple[str | None, str]:
    """保存されたトークンを返す。(トークン, 出どころ) を返す。

    出どころは "env" / "saved" / "none"。
    環境変数があればそちらを優先する（保存したものより新しい想定）。
    """
    env = os.environ.get("HF_TOKEN")
    if env:
        return env, "env"
    data = _read_config()
    token = data.get("hf_token")
    if token:
        return str(token), "saved"
    return None, "none"


def save_token(token: str) -> Path:
    """トークンを保存する。空文字なら削除と同じ扱いにしない（呼び出し側で弾く）。"""
    data = _read_config()
    data["hf_token"] = token
    return _write_config(data)


def delete_token() -> bool:
    """保存したトークンを消す。消すものが無ければ False。"""
    data = _read_config()
    if "hf_token" not in data:
        return False
    del data["hf_token"]
    _write_config(data)
    return True


def has_saved_token() -> bool:
    return bool(_read_config().get("hf_token"))


def load_settings() -> dict:
    """前回の設定（デバイス・モデル・話者数など）を返す。"""
    data = _read_config()
    return data.get("settings", {}) if isinstance(data.get("settings"), dict) else {}


def save_settings(settings: dict) -> Path:
    data = _read_config()
    data["settings"] = dict(settings)
    return _write_config(data)
