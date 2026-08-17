# -*- coding: utf-8 -*-
"""Verify a released VGLoop sequence cache against its JSON manifest."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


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
    except TypeError:
        value = torch.load(path, map_location="cpu")
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"Not a tensor: {path}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help="Defaults to the manifest directory.")
    args = parser.parse_args()

    manifest_path = args.manifest.resolve(strict=True)
    cache_dir = (args.cache_dir or manifest_path.parent).resolve(strict=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    failures = []

    for record in manifest["tensors"]:
        path = cache_dir / record["file"]
        if not path.exists():
            failures.append(f"missing: {path.name}")
            continue
        digest = sha256_file(path)
        if digest != record["sha256"]:
            failures.append(f"SHA-256 mismatch: {path.name}")
            continue
        tensor = load_tensor(path)
        if list(tensor.shape) != record["shape"]:
            failures.append(f"shape mismatch: {path.name}")
        if str(tensor.dtype) != record["dtype"]:
            failures.append(f"dtype mismatch: {path.name}")
        if not torch.isfinite(tensor).all().item():
            failures.append(f"non-finite tensor: {path.name}")

    if failures:
        raise SystemExit("Verification failed:\n  " + "\n  ".join(failures))
    print(
        f"PASS: {len(manifest['tensors'])} tensors match {manifest_path.name}; "
        f"assembly={manifest['genome_build']}, status={manifest['status']}"
    )


if __name__ == "__main__":
    main()
