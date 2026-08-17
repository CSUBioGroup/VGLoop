#!/usr/bin/env python3
"""Repository-level launcher for the formal raw-contact hPFC workflow."""

from pathlib import Path
import runpy
import sys


WORKFLOW_DIR = Path(__file__).resolve().parent / "workflows" / "hpfc_raw"
sys.path.insert(0, str(WORKFLOW_DIR))
runpy.run_path(str(WORKFLOW_DIR / "train_hpfc_raw.py"), run_name="__main__")
