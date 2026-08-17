#!/usr/bin/env python3
"""Repository-level launcher for the formal imputed-contact mES workflow."""

from pathlib import Path
import runpy
import sys


WORKFLOW_DIR = Path(__file__).resolve().parent / "workflows" / "mes_imputed"
sys.path.insert(0, str(WORKFLOW_DIR))
runpy.run_path(str(WORKFLOW_DIR / "train_mes_imputed.py"), run_name="__main__")
