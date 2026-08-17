from pathlib import Path
import subprocess
import sys


def test_cli_smoke_test():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, str(root / "VGLoop.py"), "smoke-test", "--dry-run"],
        cwd=str(root),
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    assert "smoke test passed" in result.stdout.lower()
