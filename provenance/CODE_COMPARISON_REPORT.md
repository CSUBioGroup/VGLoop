# VGLoop core-code comparison and workflow decision

## Conclusion

The two source directories are **not fully identical**, but they do not encode
contradictory definitions of the VGLoop neural network. They contain a shared
model core plus two dataset-specific workflows:

1. `workflows/mes_imputed`: mES, imputed 10-kb contacts;
2. `workflows/hpfc_raw`: hPFC, raw 10-kb contacts and `--skip-imputer`.

They must not be collapsed into one ambiguous `VGloop.py`, because doing so
would hide biologically and computationally material differences in genome,
chromosome set, data split, cell labels, and whether Stage II consumes imputed
contacts.

## SHA-256 audit of common root modules

Exact matches between the two source trees:

- `model.py`
- `metrics.py`
- `train_utils.py`
- `predict_configs.py`

Non-identical modules:

- `consensus.py`
- `embed.py`
- `imput.py`
- `loopcalling.py`
- `post.py`
- `precompute_seq_embedding.py`
- `predict.py`
- `seq_embed.py`
- `utils.py`
- the main `VGloop.py` entry point

Thus, the encoder/decoder model definitions and training metric utilities are
the same, while orchestration and dataset-facing utilities have diverged.

## Material entry-point differences

| Setting | mES imputed | hPFC raw |
|---|---|---|
| Genome/build | mm10 | hg19 |
| Chromosomes | chr1–chr19 | chr1–chr22 |
| Training chromosomes | chr1–chr10 | chr1–chr15 |
| Validation chromosomes | chr11–chr19 | chr16–chr22 |
| Stage-I imputer | trained and used | skipped in formal runs |
| Stage-II contact input | imputed 10-kb scools | raw 10-kb hPFC scool |
| Cell-label logic | mES/ES | MG, ODC, Neuron plus hPFC cell parser |

The hPFC source explicitly constructs the Stage-II graph datasets from
`finer_scool`, even if its legacy Stage-I branch is accidentally enabled.
Formal guarded logs add `--skip-imputer`, so the organized public entry point
enforces that setting and avoids unnecessary Stage-I work.

## Closely related mES copies

`VGloop_CNN_hpfc/VGloop_mES.py` and `VGloop_fixpos/VGloop.py` are nearly the
same mES workflow. The notable code-level difference is an additional
`seq_motif` ablation branch in the fixpos copy. The reported full
`seq_kmer_motif` path is unchanged by that difference. The fixpos copy is used
as the canonical organized mES entry, while both originals are preserved under
`provenance/`.

## Preservation policy

- Original entry scripts are archived byte-for-byte under `provenance/`.
- Each workflow keeps its own companion modules to prevent Python from
  silently importing a version from the other dataset.
- Absolute historical data paths remain visible in the archived scripts. They
  must be configured for a new computing environment before rerunning.
- Model checkpoints, input scools, BEDPE labels, FASTA files, and feature
  tensors are not duplicated into this source-code folder.
