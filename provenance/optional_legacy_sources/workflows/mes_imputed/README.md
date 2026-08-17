# VGLoop mES imputation workflow

## Formal entry point

```bash
python train_mes_imputed.py <run_index> <K> <ablation_mode>
```

`train_mes_imputed.py` is a byte-identical copy of:

`G:/data/VGloop_CNN_Dcon/VGloop_fixpos/VGloop.py`

## Dataset-specific behavior

- Dataset: mouse embryonic stem cells (mES).
- Genome/build configuration in the historical script: mm10, chromosomes 1–19.
- Stage I trains `ChromatinImputer` from the 100-kb coarse dataset.
- Stage I generates imputed 10-kb training and validation scools.
- Stage II trains the loop caller from those imputed 10-kb scools.
- Chromosome split: chromosomes 1–10 for training and 11–19 for validation.

This is intentionally separate from the hPFC workflow. Replacing its input
with raw hPFC data, or replacing the hPFC entry with this imputed path, would
change the reported experimental design.

## Sequence-feature reproducibility

The included `freeze_sequence_cache.py`,
`verify_sequence_cache_manifest.py`, and
`SEQUENCE_FEATURE_REPRODUCIBILITY.md` document the current policy for freezing
and verifying the chromosome-wise sequence tensors. Historical tensors should
be reproduced by exact cache reuse and SHA-256 verification, not by claiming
that the original unrecorded random CNN initialization can be regenerated.
