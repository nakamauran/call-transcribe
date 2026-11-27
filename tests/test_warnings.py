"""結果に影響しない警告の抑制のテスト.

- torch の triton 警告は logging（torch.utils.flop_counter）で出るため、
  ロガーのレベルが ERROR になっていること。
- pyannote の TF32 警告は warnings で出るため、実際に警告を出しても
  表示されないこと。

注意: pytest は実行中に warnings.filters を書き換えるため、フィルタの
中身を直接見るテストは不安定になる。警告の表示そのものを別プロセスで
確かめる。
"""
import logging
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from call_transcribe import transcribe  # noqa: F401  (読み込み時の設定が対象)

ROOT = Path(__file__).resolve().parents[1]


def test_flop_counter_logger_is_muted():
    logger = logging.getLogger("torch.utils.flop_counter")
    assert logger.level == logging.ERROR


def test_warnings_are_suppressed_in_subprocess():
    code = (
        "import sys; sys.path.insert(0, '.'); "
        "from call_transcribe import transcribe; "
        "import warnings; "
        "warnings.warn('TensorFloat-32 (TF32) has been disabled as it might lead to reproducibility issues'); "
        "warnings.warn('triton not found; flop counting will not work for triton kernels'); "
        "print('done')"
    )
    result = subprocess.run(
        [sys.executable, "-W", "default", "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "TensorFloat-32" not in result.stderr
    assert "triton not found" not in result.stderr
    assert "done" in result.stdout
