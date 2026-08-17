#!/usr/bin/env python3
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vgloop"))
runpy.run_path(str(ROOT / "vgloop" / "freeze_sequence_cache.py"), run_name="__main__")
