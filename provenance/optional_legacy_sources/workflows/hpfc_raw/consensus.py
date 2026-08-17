#!/usr/bin/env python3
"""Build a scGSLoop-style consensus from filtered VGLoop cell predictions."""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from sklearn.preprocessing import minmax_scale
from tqdm import tqdm

try:
    import cooler  # type: ignore
except ImportError:
    cooler = None


def get_chrom_sizes(file_path: str | os.PathLike[str]) -> dict[str, int]:
    sizes: dict[str, int] = {}
    with open(file_path, "r") as handle:
        for line in handle:
            chrom, size = line.split()[:2]
            sizes[chrom] = int(size)
    return sizes


def get_bin_count(base_count: int, resolution: int) -> int:
    return (base_count + resolution - 1) // resolution


def get_raw_average_pred_dfs(
    pred_dfs,
    chrom_sizes_path: str | os.PathLike[str],
    total: int,
    res: int = 10_000,
    sc_loop_threshold: float = 0.5,
) -> pd.DataFrame:
    chrom_matrices = {}
    chrom_sizes = get_chrom_sizes(chrom_sizes_path)

    for frame in tqdm(pred_dfs, total=total):
        frame = frame[frame["proba"] >= sc_loop_threshold].copy()
        if frame.empty:
            continue
        frame[["x1", "x2", "y1", "y2"]] = frame[
            ["x1", "x2", "y1", "y2"]
        ].astype("int64")
        for chrom in frame["chrom1"].unique():
            if chrom not in chrom_sizes:
                continue
            matrix_size = get_bin_count(chrom_sizes[chrom], res)
            chrom_df = frame[frame["chrom1"] == chrom]
            matrix = coo_matrix(
                (
                    chrom_df["proba"].to_numpy(),
                    (chrom_df["x1"].to_numpy() // res, chrom_df["y1"].to_numpy() // res),
                ),
                shape=(matrix_size, matrix_size),
            )
            if chrom not in chrom_matrices:
                chrom_matrices[chrom] = matrix
            else:
                chrom_matrices[chrom] += matrix

    result_frames = []
    for chrom, matrix in chrom_matrices.items():
        matrix = matrix.tocoo()
        frame = pd.DataFrame(
            {
                "chrom1": chrom,
                "x1": matrix.row * res,
                "x2": matrix.row * res + res,
                "chrom2": chrom,
                "y1": matrix.col * res,
                "y2": matrix.col * res + res,
                "proba": matrix.data,
            }
        )
        result_frames.append(frame)

    if not result_frames:
        return pd.DataFrame(
            columns=["chrom1", "x1", "x2", "chrom2", "y1", "y2", "proba"]
        )
    return pd.concat(result_frames, ignore_index=True)


def average_cells(
    cell_pred_paths,
    chrom_sizes_path: str | os.PathLike[str],
    resolution: int = 10_000,
    loop_num: int | None = None,
    threshold: float | None = None,
    percentile: float | None = None,
    sc_loop_threshold: float = 0.5,
) -> pd.DataFrame:
    paths = list(cell_pred_paths)
    pred_dfs = (
        pd.read_csv(path, header=0, index_col=False, sep="\t") for path in paths
    )
    consensus = get_raw_average_pred_dfs(
        pred_dfs,
        chrom_sizes_path,
        len(paths),
        resolution,
        sc_loop_threshold=sc_loop_threshold,
    )
    if consensus.empty:
        return consensus

    consensus["proba"] = minmax_scale(consensus["proba"].to_numpy())
    if threshold is not None:
        consensus = consensus[consensus["proba"] >= threshold]
    elif percentile is not None:
        cutoff = np.percentile(consensus["proba"], percentile)
        consensus = consensus[consensus["proba"] >= cutoff]
    elif loop_num is not None and len(consensus) > loop_num:
        cutoff = consensus["proba"].nlargest(loop_num).iloc[-1]
        consensus = consensus[consensus["proba"] >= cutoff]
    elif loop_num is None:
        raise ValueError("Provide loop_num, threshold, or percentile.")
    return consensus.sort_values("proba", ascending=False).reset_index(drop=True)


def get_chrom_df(scool_path: str | os.PathLike[str]):
    if cooler is None or not scool_path or not Path(scool_path).exists():
        return None
    cell_names = cooler.fileops.list_scool_cells(str(scool_path))
    return cooler.Cooler(str(scool_path) + "::" + cell_names[0]).chroms()[:]


def main() -> None:
    parser = argparse.ArgumentParser(description="VGLoop cell consensus")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("-p", "--percentile", type=float)
    group.add_argument("-n", "--num-loop", type=int)
    parser.add_argument("raw_scool_path")
    parser.add_argument("pred_dir")
    parser.add_argument("out_path")
    parser.add_argument("assembly_size")
    parser.add_argument("--sc-loop-threshold", type=float, default=0.5)
    args = parser.parse_args()

    get_chrom_df(args.raw_scool_path)
    paths = sorted(glob.glob(os.path.join(args.pred_dir, "*.csv")))
    result = average_cells(
        paths,
        args.assembly_size,
        resolution=10_000,
        loop_num=args.num_loop,
        percentile=args.percentile,
        sc_loop_threshold=args.sc_loop_threshold,
    )
    result.to_csv(args.out_path, sep="\t", index=False)


if __name__ == "__main__":
    main()
