"""トークン保存・読み込みの単体テスト。設定ファイルを一時フォルダに向ける。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from call_transcribe import config


def test_save_and_load_token(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "config_path", lambda: tmp_path / "config.json")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert config.load_token() == (None, "none")
    config.save_token("hf_test123")
    assert config.has_saved_token() is True
    assert config.load_token() == ("hf_test123", "saved")
    assert config.delete_token() is True
    assert config.load_token() == (None, "none")
    assert config.delete_token() is False


def test_env_takes_precedence_over_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "config_path", lambda: tmp_path / "config.json")
    monkeypatch.setenv("HF_TOKEN", "hf_from_env")
    config.save_token("hf_saved")
    assert config.load_token() == ("hf_from_env", "env")


def test_save_and_load_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "config_path", lambda: tmp_path / "config.json")
    config.save_settings({"model": "small", "device": "cpu", "speakers": 2, "diarize": True})
    assert config.load_settings() == {"model": "small", "device": "cpu", "speakers": 2, "diarize": True}
