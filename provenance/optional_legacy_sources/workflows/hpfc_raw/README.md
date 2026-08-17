# VGLoop hPFC raw-contact workflow

## Formal entry point

```bash
python train_hpfc_raw.py <run_index> <K> <ablation_mode>
```

`train_hpfc_raw.py` enforces `--skip-imputer` and executes
`train_hpfc_raw_source.py`. The latter is a byte-identical copy of:

`G:/data/VGloop_CNN_Dcon/VGloop_CNN_hpfc/VGloop.py`

Formal run logs in the source tree record commands such as:

```text
python VGloop.py 0 3 seq_kmer_motif --skip-imputer
```

## Dataset-specific behavior

- Dataset: human prefrontal cortex (hPFC).
- Genome/build configuration in the historical script: hg19, chromosomes 1–22.
- Stage-II loop calling reads the raw 10-kb hPFC scool directly.
- Chromosome split: chromosomes 1–15 for training and 16–22 for validation.
- Cell labels and leakage-controlled cell subsets are handled by the hPFC-specific `utils.py` and entry script.
- The formal workflow does not train or consume an imputer.

The archived source still contains a legacy optional Stage-I branch. The public
entry point disables it because it does not feed Stage II and was not used by
the final guarded hPFC runs.

## Why this directory has its own dependencies

The hPFC and mES trees share the same core neural-network definitions, but
their data readers, post-processing, sequence utilities, and entry logic are
not all byte-identical. Local copies are therefore retained so imports resolve
to the versions that accompanied this workflow.
