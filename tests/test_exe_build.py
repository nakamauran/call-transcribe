"""exe 化まわりのテスト。

PyInstaller は実行する OS 向けの exe しか作れないため、ここでは
spec・起動ファイル・ビルドスクリプトの形だけを検証する。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]


def test_spec_is_valid_python():
    spec = (ROOT / "call-transcribe.spec").read_text(encoding="utf-8")
    compile(spec, "call-transcribe.spec", "exec")


def test_spec_is_onedir_gui_build():
    spec = (ROOT / "call-transcribe.spec").read_text(encoding="utf-8")
    assert 'name="call-transcribe"' in spec
    assert "console=False" in spec
    assert "exclude_binaries=True" in spec
    assert "COLLECT(" in spec
    assert "app.py" in spec
    # torch / pyannote / ctranslate2 の回収が入っていること
    assert '"torch"' in spec
    assert '"pyannote.audio"' in spec
    assert '"ctranslate2"' in spec
    assert "faster_whisper" in spec


def test_app_launcher_exists_and_imports():
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "from call_transcribe.gui import main" in app
    compile(app, "app.py", "exec")


def test_build_scripts_exist():
    assert (ROOT / "build_exe.bat").is_file()
    assert (ROOT / "build_exe.ps1").is_file()
    ps1 = (ROOT / "build_exe.ps1").read_text(encoding="utf-8-sig")
    assert "pyinstaller" in ps1
    assert ".venv-build" in ps1
    assert ".venv-build-directml" in ps1
    assert '@("3.12", "3.11", "3.10")' in ps1
    assert "call-transcribe.spec" in ps1


def test_check_ffmpeg_warns_but_does_not_fail(monkeypatch):
    from call_transcribe import transcribe

    monkeypatch.setattr(transcribe.shutil, "which", lambda _: None)
    messages: list[str] = []
    assert transcribe.check_ffmpeg(log_fn=messages.append) is False
    assert messages and "警告" in messages[0]
