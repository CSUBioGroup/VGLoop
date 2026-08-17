# Reproducing main results

This document describes the intended public reproduction path. The active public workflow is the mES imputed training pipeline. Replace all placeholder paths in `configs/mes_imputed.yaml` or a local untracked path file before running.

## 1. Prepare environment

```bash
conda env create -f environment.yml
conda activate vgloop
pytest -q
```

## 2. Prepare data

1. Download raw or processed mES scool files.
2. Download the mm10 FASTA, mES k-mer features, CTCF motif features, and ES BEDPE gold standard.
3. Precompute or download sequence embedding caches.
4. Download model checkpoints and verify SHA-256 hashes.

## 3. Active mES imputed profile

```bash
python VGLoop.py validate-config --config configs/mes_imputed.yaml
python VGLoop.py train --config configs/mes_imputed.yaml
```

The imputed profile trains/uses Stage-I imputation and then trains the Stage-II loop caller on imputed 10-kb contacts.

### Native consensus operating points

Complete score-zero rankings are retained for AUPR and Top-N evaluation. The
publication Native call sets use the explicit gates recorded in
`configs/native_operating_points.yaml`. Briefly, the fractions retained by
scGSLoop at score 0.5 were mapped onto the VGLoop score distributions. This
gave strict single-cell gates of `score > 0.596950` for hPFC and
`score > 0.947430` for mES, followed by strict consensus-score gates above
the cell-type-specific p98.5 cutoff for hPFC and p97.35 for mES. The value
0.5 is therefore a comparator reference point, not the final VGLoop cutoff.

## 4. Optional hPFC raw profile

The hPFC raw profile is intentionally commented out in the public default release. It is retained because it supports hPFC/depth-analysis provenance, but it uses a different genome, chromosome split, cell-type label set, and raw/no-imputation contact mode.

```bash
# Optional only after data deposition and local reactivation:
# cp configs/hpfc_raw.yaml configs/hpfc_raw.local.yaml
# Edit configs/hpfc_raw.local.yaml: uncomment all hPFC fields and replace every /path/to/... value.
# python VGLoop.py validate-config --config configs/hpfc_raw.local.yaml --allow-optional
# python VGLoop.py train --config configs/hpfc_raw.local.yaml --allow-optional
```

## 5. Depth-titration supplement

The controlled hPFC depth analysis should be documented separately from the main package execution because it creates many downsampled scool files and prediction outputs. Keep the exact downsampling seeds, retained-contact fractions, Top-N thresholds, and strict one-to-one matching settings fixed before evaluating results.
