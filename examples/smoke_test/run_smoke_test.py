#!/usr/bin/env python3
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[2]
cmd = [sys.executable, str(root / "VGLoop.py"), "smoke-test", "--dry-run"]
raise SystemExit(subprocess.call(cmd, cwd=str(root)))
