# -*- coding: utf-8 -*-
"""Freeze an EXISTING VGLoop sequence cache without regenerating it.

The generated manifest makes the exact tensors used by an analysis citable and
verifiable.  It does not pretend that an unknown historical random seed or CNN
state can be reconstructed.
"""

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

from seq_embed import sequence_feature_spec


def sha256_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def load_tensor(path: Path) -> torch.Tensor:
    try:
        value = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # older PyTorch
        value = torch.load(path, map_location="cpu")
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{path} does not contain a tensor")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--genome-build", required=True)
    parser.add_argument("--chroms", required=True,
                        help="Expected ordered list, e.g. chr1,...,chr22")
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--fasta-name", default=None,
                        help="Recorded label only; does not assert a checksum.")
    parser.add_argument("--fasta-sha256", default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    args.chroms = [x.strip() for x in args.chroms.split(",") if x.strip()]
    return args


def main() -> None:
    args = parse_args()
    cache_dir = args.cache_dir.resolve(strict=True)
    output = args.output or cache_dir / "legacy_cache_manifest.json"
    output = output.resolve()
    if output.exists() and not args.force:
        raise FileExistsError(f"Manifest already exists: {output}")

    expected_names = {f"{chrom}.pt" for chrom in args.chroms}
    actual_paths = sorted(cache_dir.glob("chr*.pt"), key=lambda p: p.name)
    actual_names = {path.name for path in actual_paths}
    missing = sorted(expected_names - actual_names)
    unexpected = sorted(actual_names - expected_names)
    if missing or unexpected:
        raise ValueError(
            f"Chromosome cache mismatch; missing={missing}, unexpected={unexpected}"
        )

    records = []
    for chrom in args.chroms:
        path = cache_dir / f"{chrom}.pt"
        tensor = load_tensor(path)
        if tensor.ndim != 2 or tensor.shape[1] != args.embed_dim:
            raise ValueError(
                f"Invalid tensor shape for {chrom}: {tuple(tensor.shape)}; "
                f"expected [n_bins, {args.embed_dim}]"
            )
        if not torch.isfinite(tensor).all().item():
            raise ValueError(f"Non-finite value detected in {path}")
        records.append({
            "chrom": chrom,
            "file": path.name,
            "size_bytes": path.stat().st_size,
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "sha256": sha256_file(path),
        })

    here = Path(__file__).resolve().parent
    source_records = []
    for name in ("seq_embed.py", "precompute_seq_embedding.py",
                 "freeze_sequence_cache.py"):
        path = here / name
        source_records.append({"file": name, "sha256": sha256_file(path)})

    manifest = {
        "status": "legacy-fixed-paper-input",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "cache_directory": str(cache_dir),
        "genome_build": args.genome_build,
        "chromosomes": args.chroms,
        "feature_spec": sequence_feature_spec(args.embed_dim),
        "historical_generation": {
            "cnn_state_dict_available": False,
            "initialization_seed_available": False,
            "exact_regeneration_from_fasta_claimed": False,
            "authoritative_reproducibility_object": "the checksummed tensor files",
        },
        "reference_fasta": {
            "name": args.fasta_name,
            "sha256": args.fasta_sha256,
            "verified_for_this_legacy_cache": bool(args.fasta_sha256),
        },
        "software_used_for_audit": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
        },
        "source_snapshots": source_records,
        "tensors": records,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(f"Verified and froze {len(records)} tensors: {output}")


if __name__ == "__main__":
    main()
