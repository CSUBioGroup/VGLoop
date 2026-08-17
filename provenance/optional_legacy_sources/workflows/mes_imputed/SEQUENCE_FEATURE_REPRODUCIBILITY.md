# VGLoop sequence-feature reproducibility contract

## Paper caches (do not regenerate)

The chromosome tensors already used by the paper are the authoritative fixed
inputs.  Their historical random CNN seed and state dictionary were not
retained, so no seed is assigned retrospectively.  Reproducibility of the
reported model inputs is provided by distributing the tensors together with
`legacy_cache_manifest.json` and verifying every SHA-256 digest before use.

- mm10: `data/mes/chr1.pt` through `chr19.pt`
- hg19: `data/seq_embedding_cache/chr1.pt` through `chr22.pt`

## Feature definition

- Assembly-specific autosomes are explicitly enumerated.
- Bins are zero-based, half-open, 10,000-bp intervals starting at coordinate 0.
- The terminal bin is right-padded with `N` to 10,000 bp.
- Sequences are uppercased and encoded in A/C/G/T channel order.
- A, C, G and T are one-hot; `N` and every other character are all-zero.
- No reverse-complement augmentation or strand reorientation is applied.
- The untrained CNN is Conv(4->32,k=7,p=3), ReLU,
  Conv(32->64,k=7,p=3), ReLU, global average pooling and Linear(64->128).

`seq_embed.py` is the executable specification.  A change to any rule requires
a new feature-spec version and a new cache directory.

## New reconstructable releases

Use `precompute_seq_embedding.py` with an exact FASTA, explicit assembly and
chromosome list.  It defaults to CPU and seed 20250113, saves the encoder state,
FASTA checksum, tensor checksums, software versions and a complete manifest.
Never point it at either paper-cache directory.

Example mm10 release:

```bash
python precompute_seq_embedding.py \
  --fasta /path/mm10.fa \
  --cache-dir /new/path/mm10_seq_v1_seed20250113 \
  --genome-build mm10 \
  --chroms chr1,chr2,chr3,chr4,chr5,chr6,chr7,chr8,chr9,chr10,chr11,chr12,chr13,chr14,chr15,chr16,chr17,chr18,chr19
```

For hg19 use an independent new directory and explicitly enumerate chr1-chr22.
