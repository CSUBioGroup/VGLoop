#!/usr/bin/env python3
"""scGSLoop-style consensus calling for VGLoop prediction files."""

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
except ImportError:  # cooler is not needed for the current averaging logic.
    cooler = None


def get_chrom_sizes(file_path: str | os.PathLike[str]) -> dict[str, int]:
    sizes: dict[str, int] = {}
    with open(file_path, "r") as fp:
        for line in fp:
            chrom, size = line.split()[:2]
            sizes[chrom] = int(size)
    return sizes


def get_bin_count(base_count: int, resolution: int) -> int:
    if base_count % resolution != 0:
        return int(base_count / resolution) + 1
    return int(base_count / resolution)


def get_raw_average_pred_dfs(
    pred_dfs,
    chrom_sizes_path: str | os.PathLike[str],
    total: int,
    res: int = 10000,
    sc_loop_threshold: float = 0.5,
) -> pd.DataFrame:
    chrom_matrices = {}
    chrom_sizes = get_chrom_sizes(chrom_sizes_path)
    for df in tqdm(pred_dfs, total=total):
        df = df[df["proba"] > sc_loop_threshold].copy()
        if df.empty:
            continue
        df.loc[:, ["x1", "x2", "y1", "y2"]] = df[["x1", "x2", "y1", "y2"]].astype("int64")
        for chrom in df["chrom1"].unique():
            if chrom not in chrom_sizes:
                continue
            mat_shape = get_bin_count(chrom_sizes[chrom], res)
            chrom_df = df[df["chrom1"] == chrom][["x1", "x2", "y1", "y2", "proba"]]
            row = chrom_df["x1"].to_numpy() // res
            col = chrom_df["y1"].to_numpy() // res
            data = chrom_df["proba"].to_numpy()
            mat = coo_matrix((data, (row, col)), shape=(mat_shape, mat_shape))
            if chrom not in chrom_matrices:
                chrom_matrices[chrom] = mat
            else:
                chrom_matrices[chrom] += mat

    result_dfs = []
    for chrom, mat in chrom_matrices.items():
        mat = mat.tocoo()
        df = pd.DataFrame(
            {
                "x1": mat.row * res,
                "x2": mat.row * res + res,
                "y1": mat.col * res,
                "y2": mat.col * res + res,
                "proba": mat.data,
            }
        )
        df["chrom1"], df["chrom2"] = chrom, chrom
        result_dfs.append(df[["chrom1", "x1", "x2", "chrom2", "y1", "y2", "proba"]])

    if not result_dfs:
        return pd.DataFrame(columns=["chrom1", "x1", "x2", "chrom2", "y1", "y2", "proba"])
    return pd.concat(result_dfs, ignore_index=True)


def average_cells(
    cell_pred_paths,
    chrom_sizes_path: str | os.PathLike[str],
    resolution: int = 10000,
    loop_num: int | None = None,
    threshold: float | None = None,
    percentile: float | None = None,
    sc_loop_threshold: float = 0.5,
) -> pd.DataFrame:
    cell_pred_paths = list(cell_pred_paths)
    pred_dfs = (pd.read_csv(pred_path, header=0, index_col=False, sep="\t") for pred_path in cell_pred_paths)
    average_pred = get_raw_average_pred_dfs(
        pred_dfs,
        chrom_sizes_path,
        len(cell_pred_paths),
        resolution,
        sc_loop_threshold=sc_loop_threshold,
    )
    if average_pred.empty:
        return average_pred

    proba_mat = average_pred["proba"].to_numpy()[..., np.newaxis]
    average_pred["proba"] = minmax_scale(proba_mat[:, 0], feature_range=(0, 1))
    if threshold is not None:
        average_pred = average_pred[average_pred["proba"] > threshold]
    elif percentile is not None:
        cutoff = np.percentile(average_pred["proba"], percentile)
        average_pred = average_pred[average_pred["proba"] > cutoff]
    else:
        if loop_num is None:
            raise ValueError("Must provide loop_num, threshold, or percentile.")
        if len(average_pred) > loop_num:
            cutoff = average_pred["proba"].nlargest(loop_num).iloc[-1]
            average_pred = average_pred[average_pred["proba"] > cutoff]
    return average_pred.sort_values("proba", ascending=False).reset_index(drop=True)


def get_chrom_df(scool_path: str | os.PathLike[str]):
    if cooler is None or not scool_path or not Path(scool_path).exists():
        return None
    cell_names = cooler.fileops.list_scool_cells(str(scool_path))
    return cooler.Cooler(str(scool_path) + "::" + cell_names[0]).chroms()[:]


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("-p", "--percentile", dest="percentile", type=float)
    group.add_argument("-n", "--num-loop", dest="num_loop", type=int)
    parser.add_argument("raw_scool_path", type=str)
    parser.add_argument("pred_dir", type=str)
    parser.add_argument("out_path", type=str)
    parser.add_argument("assembly_size", type=str)
    parser.add_argument("--sc-loop-threshold", type=float, default=0.5)
    args = parser.parse_args()

    # Kept for CLI compatibility with scGSLoop; consensus calculation below uses
    # the chrom sizes file directly.
    get_chrom_df(args.raw_scool_path)

    cell_pred_paths = glob.glob(os.path.join(args.pred_dir, "*.csv"))
    result_df = average_cells(
        cell_pred_paths,
        args.assembly_size,
        resolution=10000,
        loop_num=args.num_loop,
        percentile=args.percentile,
        sc_loop_threshold=args.sc_loop_threshold,
    )
    result_df.to_csv(args.out_path, sep="\t", index=False)


if __name__ == "__main__":
    main()
