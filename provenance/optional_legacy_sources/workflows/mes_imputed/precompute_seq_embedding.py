# -*- coding: utf-8 -*-
"""Create a versioned, deterministic VGLoop sequence-feature cache.

This program is for NEW cache releases.  It deliberately refuses to overwrite
an existing chromosome cache unless ``--overwrite`` is supplied.  The tensors
already used by the paper must be frozen with ``freeze_sequence_cache.py`` and
must not be regenerated merely to add a seed retrospectively.
"""

import argparse
import hashlib
import json
import os
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyfaidx
import torch
from pyfaidx import Fasta

from seq_embed import (
    BIN_SIZE_BP,
    SEQUENCE_FEATURE_SPEC_VERSION,
    SequenceEmbeddingCore,
    sequence_feature_spec,
)


def sha256_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fasta", required=True, type=Path,
                        help="Exact uncompressed reference FASTA.")
    parser.add_argument("--cache-dir", required=True, type=Path,
                        help="NEW output directory; do not point at paper caches.")
    parser.add_argument("--genome-build", required=True,
                        help="Assembly label, for example mm10 or hg19.")
    parser.add_argument("--chroms", required=True,
                        help="Explicit comma-separated contigs, e.g. chr1,...,chr22.")
    parser.add_argument("--seed", type=int, default=20250113)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--resolution", type=int, default=BIN_SIZE_BP)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="CPU is the preferred archival setting.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Explicitly permit replacement in the NEW directory.")
    args = parser.parse_args()
    args.chroms = [x.strip() for x in args.chroms.split(",") if x.strip()]
    if not args.chroms:
        parser.error("--chroms must contain at least one contig")
    if args.resolution != BIN_SIZE_BP:
        parser.error(
            f"{SEQUENCE_FEATURE_SPEC_VERSION} requires --resolution={BIN_SIZE_BP}; "
            "use a new spec version before changing bin size"
        )
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device=cuda requested but CUDA is unavailable")
    return args


def configure_determinism(seed: int) -> None:
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def main() -> None:
    args = parse_args()
    fasta = args.fasta.resolve(strict=True)
    out_dir = args.cache_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    protected = [out_dir / f"{chrom}.pt" for chrom in args.chroms]
    protected += [out_dir / "sequence_encoder.pt", out_dir / "manifest.json"]
    existing = [str(path) for path in protected if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Refusing to overwrite an existing cache. Use a new directory. "
            f"Existing paths include: {existing[:5]}"
        )

    configure_determinism(args.seed)
    device = torch.device(args.device)
    genome = Fasta(str(fasta))

    missing = [chrom for chrom in args.chroms if chrom not in genome.keys()]
    if missing:
        raise KeyError(f"Contigs absent from FASTA: {missing}")

    encoder = SequenceEmbeddingCore(
        embed_dim=args.embed_dim, encoder_type="cnn", device=device
    ).to(device)
    encoder.eval()

    encoder_path = out_dir / "sequence_encoder.pt"
    torch.save({
        "spec_version": SEQUENCE_FEATURE_SPEC_VERSION,
        "seed": args.seed,
        "state_dict": encoder.state_dict(),
        "feature_spec": sequence_feature_spec(args.embed_dim),
    }, encoder_path)

    records = []
    for chrom in args.chroms:
        sequence = genome[chrom][:].seq.upper()
        chrom_length = len(sequence)
        n_bins = (chrom_length + args.resolution - 1) // args.resolution
        embeddings = []

        for index in range(n_bins):
            start = index * args.resolution
            end = min(start + args.resolution, chrom_length)
            window = sequence[start:end]
            if len(window) < args.resolution:
                window += "N" * (args.resolution - len(window))
            with torch.no_grad():
                embeddings.append(encoder.embed_sequence(window).cpu())

        tensor = torch.stack(embeddings, dim=0).to(torch.float32)
        tensor_path = out_dir / f"{chrom}.pt"
        torch.save(tensor, tensor_path)
        records.append({
            "chrom": chrom,
            "chrom_length_bp": chrom_length,
            "num_bins": n_bins,
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "file": tensor_path.name,
            "sha256": sha256_file(tensor_path),
        })

    manifest = {
        "status": "reconstructable-versioned-cache",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "genome_build": args.genome_build,
        "fasta": {"path_at_generation": str(fasta), "sha256": sha256_file(fasta)},
        "chromosomes": args.chroms,
        "seed": args.seed,
        "device": args.device,
        "feature_spec": sequence_feature_spec(args.embed_dim),
        "encoder_checkpoint": {
            "file": encoder_path.name,
            "sha256": sha256_file(encoder_path),
        },
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "numpy": np.__version__,
            "pyfaidx": pyfaidx.__version__,
        },
        "source_snapshots": [
            {"file": name, "sha256": sha256_file(Path(__file__).resolve().parent / name)}
            for name in ("seq_embed.py", "precompute_seq_embedding.py")
        ],
        "tensors": records,
    }
    with (out_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print(f"Wrote {len(records)} chromosome tensors and manifest to {out_dir}")


if __name__ == "__main__":
    main()
