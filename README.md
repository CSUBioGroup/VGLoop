# VGLoop

VGLoop is a graph-learning workflow for detecting regulatory chromatin loops from single-cell Hi-C contact maps. This folder is a publication-oriented source-code draft prepared for Genome Biology submission. It separates the public API, configuration templates, smoke-test scaffolding, documentation, and provenance snapshots of the historical analysis scripts.

## Repository status

This is a draft public-code package. It is intended to be converted into a GitHub release and then archived to Zenodo/Figshare for a versioned DOI before manuscript submission.

The public default workflow is the mES imputed training pipeline. Historical scripts with site-specific absolute paths are retained only under `provenance/optional_legacy_sources/` for auditability.

## Workflow policy

VGLoop originally contained two manuscript workflows. For public release, the active code path is intentionally anchored on the mES imputed workflow first.

| Status | Profile | Dataset | Genome | Contact mode | Stage-II loop-caller input |
|---|---|---|---|---|---|
| Active default | `mes_imputed` | mouse embryonic stem cells | mm10 | imputed | imputed 10-kb scool |
| Commented optional template | `hpfc_raw` | human prefrontal cortex | hg19 | raw | raw 10-kb scool |

The hPFC raw workflow is not deleted. It is kept as a commented template in `configs/hpfc_raw.yaml`, an inactive helper in `scripts/train_hpfc_raw_optional.py`, and historical source snapshots in `provenance/optional_legacy_sources/`. This avoids presenting two partially different workflows as equal public entry points while preserving the hPFC/depth-analysis provenance.

## Quick start

Create the environment:

```bash
conda env create -f environment.yml
conda activate vgloop
```

Inspect the active mES profile:

```bash
python VGLoop.py validate-config --config configs/mes_imputed.yaml
```

Prepare the default training command:

```bash
python scripts/train.py
```

Run a no-data smoke test:

```bash
python VGLoop.py smoke-test --dry-run
pytest -q
```

Actual training and prediction require scool files, sequence feature caches, k-mer/motif features, BEDPE labels, and model checkpoints. See `docs/data_availability.md` and `configs/paths.example.yaml`. Final publication call-set thresholds are frozen separately in `configs/native_operating_points.yaml` and explained in `docs/reproduce_main_results.md`.

## Optional hPFC workflow

The hPFC raw workflow remains documented but inactive. To reactivate it after data deposition, copy `configs/hpfc_raw.yaml` to an untracked local file, uncomment the block, replace every path, and run VGLoop with `--allow-optional`. See `docs/hpfc_optional_workflow.md`.

## Publication checklist

Before GitHub release:

- Confirm the open-source license with all authors.
- Replace placeholder DOI/URL fields in `CITATION.cff` and documentation.
- Upload model checkpoints and demo data to Zenodo/Figshare/OSF, not GitHub.
- Replace private file paths with user-provided YAML paths.
- Decide whether hPFC raw remains optional/commented or is reactivated with deposited data.
- Run `pytest -q` and at least one documented smoke test on a clean machine.
- Create a GitHub release and archive that exact release to Zenodo/Figshare.

## Directory map

```text
VGLoop_public_repo/
├─ VGLoop.py                     # public CLI draft
├─ configs/                      # active mES profile and optional hPFC template
├─ vgloop/                       # core Python modules copied from the audited source
├─ scripts/                      # public entry points and optional hPFC note
├─ examples/smoke_test/          # no-data smoke-test scaffold
├─ tests/                        # import/config/smoke tests
├─ docs/                         # data, reproduction, architecture, release notes
└─ provenance/                   # historical source snapshots and SHA-256 audit files
```

## Citation

Use the information in `CITATION.cff` after replacing placeholder authors, DOI, and release URL.

## License

This draft uses the MIT License as an OSI-compatible placeholder. Confirm with all contributors before public release.
