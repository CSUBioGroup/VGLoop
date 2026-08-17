#!/usr/bin/env python3
"""Inactive hPFC raw training template.

The public default VGLoop training script follows the mES imputed workflow. The
hPFC raw workflow is kept for provenance and optional reactivation because it
uses a different genome, chromosome split, label set, and raw/no-imputation
contact mode. Do not run this file as part of the default public release.
"""

raise SystemExit(
    "hPFC raw training is intentionally inactive in the public default release. "
    "See docs/hpfc_optional_workflow.md, copy configs/hpfc_raw.yaml to an "
    "untracked local config, uncomment it, replace all paths, and run VGLoop.py "
    "with --allow-optional if this workflow is needed."
)

# Reactivation outline after data deposition:
# python VGLoop.py train --config configs/hpfc_raw.local.yaml --allow-optional
#
# Historical hPFC runs used contact_mode: raw and skipped Stage-I imputation.
# The archived source is retained under provenance/optional_legacy_sources/.
