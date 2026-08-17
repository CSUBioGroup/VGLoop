# Public Repository Readiness Audit

Draft location: repository root of this public-code draft
Source snapshot: audited local VGLoop source tree; historical copies are retained under `provenance/optional_legacy_sources/`
Audit date: 2026-08-15

## Ready in this draft

- Publication-oriented repository layout is present: `vgloop/`, `configs/`, `scripts/`, `examples/`, `tests/`, `docs/`, and `provenance/`.
- Public CLI entry point is present at `VGLoop.py`.
- Active public workflow is anchored on `configs/mes_imputed.yaml`: mES, mm10, imputed contacts.
- `configs/hpfc_raw.yaml` is retained as an annotated inactive/commented template for the hPFC raw workflow.
- Active public files outside `provenance/` passed the private-path scan for server-home and local-drive path patterns.
- Large binary/data extensions were not found in the draft repository.
- No-data smoke test and active mES config validation passed.
- `environment.yml` and `requirements.txt` were synchronized to the original VGLoop Python 3.8 / PyTorch 1.13.1 CUDA 11.7 environment.

## Still placeholders before GitHub/Zenodo release

- Replace placeholder GitHub URL, DOI, title metadata, and author metadata in `CITATION.cff` and docs.
- Confirm the final OSI-compatible license with all contributors. MIT is currently used as a placeholder.
- Deposit trained model checkpoints, scool/cool data, reference-dependent feature files, labels, and full prediction outputs outside GitHub.
- Add repository links and accession/DOI information to `docs/data_availability.md`.
- Run the active mES workflow in a clean Linux environment after public paths and deposited data are available.
- Decide whether hPFC raw remains commented/optional or is reactivated with public data paths and checksums.

## Deliberately retained only for provenance

- Historical workflow snapshots with original absolute paths are stored under `provenance/optional_legacy_sources/` for auditability.
- `provenance/SOURCE_MANIFEST_SHA256_PRIVATE_PATHS.tsv` is an internal audit artifact and should be removed or replaced before the final public GitHub release.

## Verification commands used

```bash
python VGLoop.py smoke-test --dry-run
python VGLoop.py validate-config --config configs/mes_imputed.yaml
```
