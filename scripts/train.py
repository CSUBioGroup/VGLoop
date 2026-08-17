#!/usr/bin/env python3
"""Default training wrapper for the active mES imputed public workflow.

With no arguments this script prepares the mES imputed profile. Advanced users
may pass explicit VGLoop.py arguments, for example another local config.
"""

from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]

if len(sys.argv) == 1:
    sys.argv.extend(["train", "--config", str(ROOT / "configs" / "mes_imputed.yaml")])

sys.path.insert(0, str(ROOT))
runpy.run_path(str(ROOT / "VGLoop.py"), run_name="__main__")
