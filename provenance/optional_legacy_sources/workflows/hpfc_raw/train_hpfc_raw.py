#!/usr/bin/env python3
"""Run the archived hPFC VGLoop workflow in its formal raw-input mode.

The historical source accepts ``--skip-imputer`` as its fifth positional
argument.  Formal hPFC runs used that flag.  This small public entry point
enforces the same choice and then executes the byte-identical archived source.
No model, feature, split, or training logic is reimplemented here.
"""

from pathlib import Path
import runpy
import sys


VALID_SKIP_FLAGS = {"--skip-imputer", "skip_imputer", "skip-imputer"}


def main() -> None:
    if len(sys.argv) <= 4:
        sys.argv.append("--skip-imputer")
    elif sys.argv[4] not in VALID_SKIP_FLAGS:
        raise SystemExit(
            "hPFC formal workflow is raw/no-imputation. "
            "The fifth argument must be --skip-imputer."
        )

    source = Path(__file__).with_name("train_hpfc_raw_source.py")
    runpy.run_path(str(source), run_name="__main__")


if __name__ == "__main__":
    main()
