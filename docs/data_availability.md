# Data availability

VGLoop requires single-cell Hi-C contact maps and genome annotation resources that are too large for GitHub.

## Do not store in GitHub

- `.scool`, `.cool`, `.mcool`, `.h5`, and other full contact-map files
- FASTA genome files
- full k-mer and motif feature matrices
- model checkpoints (`.pt`, `.pth`)
- full prediction outputs

## Recommended public deposits

| Asset | Recommended location | Manuscript note |
|---|---|---|
| Source code release | GitHub release archived to Zenodo/Figshare | Include repository URL, version tag, DOI, license |
| Model checkpoints | Zenodo/Figshare/OSF | Include SHA-256 hashes and download script |
| Small smoke-test data | GitHub if tiny, otherwise Zenodo | Must run in minutes |
| Raw/public sequencing data | GEO/SRA/4DN or source publication repository | Cite accession numbers |
| Processed scool/features | Zenodo/Figshare | Include exact generation scripts and hashes |

## Code availability template

The VGLoop source code will be available at `https://github.com/<ORG>/VGLoop` under the MIT License. The exact version used in this manuscript will be archived at Zenodo/Figshare with DOI `10.5281/zenodo.TBD`. Model checkpoints and processed feature resources will be deposited separately with SHA-256 checksums.
