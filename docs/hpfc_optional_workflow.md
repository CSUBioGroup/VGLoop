# Optional hPFC Raw Workflow

The public default VGLoop release is anchored on the mES imputed workflow. The hPFC raw workflow is retained as a commented optional template rather than an active default script.

## Why it is inactive by default

The hPFC workflow differs from the mES workflow in several coupled settings:

- Dataset: hPFC instead of mES.
- Genome: hg19 instead of mm10.
- Chromosome split: chr1-15 / chr16-22 instead of chr1-10 / chr11-19.
- Labels: MG, ODC, and Neuron instead of ES.
- Contact mode: raw 10-kb contacts instead of Stage-I-imputed 10-kb contacts.

Keeping this workflow commented avoids making the public repository look like two equivalent one-command pipelines before the hPFC data, paths, and checksums are deposited.

## How to reactivate

1. Copy `configs/hpfc_raw.yaml` to an untracked local file, for example `configs/hpfc_raw.local.yaml`.
2. Uncomment the YAML block.
3. Replace every `/path/to/...` placeholder with a real local or downloaded path.
4. Verify that the hPFC raw workflow skips Stage-I imputation.
5. Run with `--allow-optional`:

```bash
python VGLoop.py validate-config --config configs/hpfc_raw.local.yaml --allow-optional
python VGLoop.py train --config configs/hpfc_raw.local.yaml --allow-optional
```

The archived hPFC source snapshot remains under `provenance/optional_legacy_sources/workflows/hpfc_raw/` for auditability.
