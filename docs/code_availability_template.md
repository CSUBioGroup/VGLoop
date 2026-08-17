# Code Availability Template

The source code for VGLoop is available at: [GitHub URL to be added]. The version used for this manuscript will be archived at Zenodo/Figshare before submission: [DOI to be added].

Software name: VGLoop
Project home page: [GitHub URL to be added]
Archived version: [Zenodo/Figshare DOI to be added]
Operating system(s): Linux; tested public scaffold also runs basic validation on Windows
Programming language: Python 3.8
License: MIT License placeholder; confirm with all contributors before public release
Dependencies: see `environment.yml` and `requirements.txt`; the reference environment uses PyTorch 1.13.1 with CUDA 11.7
Installation: `conda env create -f environment.yml && conda activate vgloop`
Smoke test: `python VGLoop.py smoke-test --dry-run`
Main workflow: `mes_imputed`; `hpfc_raw` is retained as a commented optional template in `configs/`

Large input data, single-cell Hi-C contact maps, reference genomes, feature tables, trained checkpoints, and full prediction outputs are not stored in the GitHub repository. These files should be deposited in an appropriate public data repository and linked from `docs/data_availability.md` before submission.


