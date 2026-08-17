#!/usr/bin/env python3
"""Validated post-processing utilities for VGLoop BEDPE predictions.

The scGSLoop/SnapHiC region-filter files contain 10 kb bins. A loop is
removed when either anchor bin is present in the filter list. This exact-bin
lookup replaces the previous PyRanges/subtract/index implementation, whose
fragment indices did not reliably identify the original loops.
"""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path
from typing import Iterable

import pandas as pd
from tqdm import tqdm


BEDPE_COLUMNS = ["chrom1", "x1", "x2", "chrom2", "y1", "y2", "proba"]
COORD_COLUMNS = ["x1", "x2", "y1", "y2"]
GROUP_COLUMNS = ["chrom1", "x1", "x2", "chrom2", "y1", "y2"]


def _normalize_chromosomes(values: pd.Series) -> pd.Series:
    chroms = values.astype(str)
    return chroms.where(chroms.str.startswith("chr"), "chr" + chroms)


def _coerce_bedpe_types(df: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in BEDPE_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required BEDPE columns: {missing}")

    out = df[BEDPE_COLUMNS].copy()
    for column in COORD_COLUMNS:
        out[column] = pd.to_numeric(out[column], errors="raise").astype("int64")
    out["proba"] = pd.to_numeric(out["proba"], errors="raise")
    out["chrom1"] = _normalize_chromosomes(out["chrom1"])
    out["chrom2"] = _normalize_chromosomes(out["chrom2"])
    return out


def up_lower_tria_vote(df: pd.DataFrame) -> pd.DataFrame:
    """Keep cis loops, orient anchors left-to-right, and average duplicates."""
    if df.empty:
        return _coerce_bedpe_types(df)

    out = _coerce_bedpe_types(df)
    out = out[out["chrom1"] == out["chrom2"]].copy()

    reverse_mask = out["x1"] > out["y1"]
    out.loc[reverse_mask, ["x1", "y1"]] = out.loc[
        reverse_mask, ["y1", "x1"]
    ].to_numpy()
    out.loc[reverse_mask, ["x2", "y2"]] = out.loc[
        reverse_mask, ["y2", "x2"]
    ].to_numpy()
    return out.groupby(GROUP_COLUMNS, as_index=False)["proba"].mean()


def remove_short_distance_loops(
    df: pd.DataFrame,
    min_dist: int = 100_000,
    max_dist: int = 1_000_000,
) -> pd.DataFrame:
    """Keep cis loops whose anchor-start distance is in [min_dist, max_dist]."""
    if min_dist < 0 or max_dist < min_dist:
        raise ValueError("Require 0 <= min_dist <= max_dist.")
    if df.empty:
        return _coerce_bedpe_types(df)

    out = _coerce_bedpe_types(df)
    out = out[out["chrom1"] == out["chrom2"]].copy()
    distance = out["y1"] - out["x1"]
    return out[(distance >= min_dist) & (distance <= max_dist)].copy()


def deduplicate_bedpe_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return _coerce_bedpe_types(df)
    return (
        _coerce_bedpe_types(df)
        .groupby(GROUP_COLUMNS, as_index=False)["proba"]
        .mean()
        .sort_values("proba", ascending=False)
        .reset_index(drop=True)
    )


def deduplicate_bedpe_dir(bedpe_dir: str | os.PathLike[str]) -> None:
    paths = glob.glob(os.path.join(os.fspath(bedpe_dir), "*.csv"))
    for bedpe_path in tqdm(paths, desc="Deduplicating files"):
        try:
            frame = pd.read_csv(bedpe_path, sep="\t", header=0)
            deduplicate_bedpe_df(frame).to_csv(
                bedpe_path, sep="\t", header=True, index=False
            )
        except Exception as exc:  # pragma: no cover - batch diagnostics
            print(f"Error deduplicating {bedpe_path}: {exc}")
            raise


def clean_output_dir(out_dir: str | os.PathLike[str]) -> None:
    path = Path(out_dir)
    path.mkdir(parents=True, exist_ok=True)
    for csv_path in path.glob("*.csv"):
        csv_path.unlink()


def _read_filter_bins(
    filter_path: str | os.PathLike[str],
) -> tuple[pd.DataFrame, set[tuple[str, int]]]:
    filter_df = pd.read_csv(
        filter_path,
        sep="\t",
        header=None,
        usecols=[0, 1, 2],
        names=["chrom", "start", "end"],
        dtype={"chrom": "str", "start": "int64", "end": "int64"},
    ).drop_duplicates()
    filter_df["chrom"] = _normalize_chromosomes(filter_df["chrom"])
    filter_bins = set(zip(filter_df["chrom"], filter_df["start"].astype(int)))
    return filter_df, filter_bins


class PostProcessor:
    def __init__(self) -> None:
        self.filter_bins: set[tuple[str, int]] | None = None
        self.filter_df: pd.DataFrame | None = None

    def read_filter_file(self, filter_path: str | os.PathLike[str]) -> None:
        print(f"Reading filter regions from {filter_path}...")
        self.filter_df, self.filter_bins = _read_filter_bins(filter_path)
        print(f"Loaded {len(self.filter_bins)} unique blacklist/filter bins.")

    def remove_invalid_loops(
        self,
        df: pd.DataFrame,
        proba_threshold: float | None = None,
        min_dist: int = 100_000,
        max_dist: int = 1_000_000,
    ) -> pd.DataFrame:
        if self.filter_bins is None:
            raise ValueError("Must call read_filter_file before remove_invalid_loops.")

        clean_df = up_lower_tria_vote(df)
        clean_df = remove_short_distance_loops(
            clean_df, min_dist=min_dist, max_dist=max_dist
        )
        if proba_threshold is not None:
            clean_df = clean_df[clean_df["proba"] >= proba_threshold].copy()
        if clean_df.empty:
            return clean_df

        anchor1 = zip(clean_df["chrom1"], clean_df["x1"].astype(int))
        anchor2 = zip(clean_df["chrom2"], clean_df["y1"].astype(int))
        bad_mask = pd.Series(
            [left in self.filter_bins or right in self.filter_bins for left, right in zip(anchor1, anchor2)],
            index=clean_df.index,
        )
        return deduplicate_bedpe_df(clean_df.loc[~bad_mask].copy())

    def remove_invalid_loops_in_dir(
        self,
        in_dir: str | os.PathLike[str],
        out_dir: str | os.PathLike[str],
        filter_path: str | os.PathLike[str],
        proba_threshold: float | None = None,
        min_dist: int = 100_000,
        max_dist: int = 1_000_000,
        clean_output: bool = False,
        summary_path: str | os.PathLike[str] | None = None,
    ) -> pd.DataFrame:
        self.read_filter_file(filter_path)

        input_dir = Path(in_dir)
        output_dir = Path(out_dir)
        if clean_output:
            clean_output_dir(output_dir)
        else:
            output_dir.mkdir(parents=True, exist_ok=True)

        rows: list[dict[str, object]] = []
        pred_paths = sorted(input_dir.glob("*.csv"))
        for pred_path in tqdm(pred_paths, desc="Filtering prediction files"):
            frame = pd.read_csv(pred_path, header=0, sep="\t")
            clean_df = self.remove_invalid_loops(
                frame,
                proba_threshold=proba_threshold,
                min_dist=min_dist,
                max_dist=max_dist,
            )
            output_path = output_dir / pred_path.name
            if clean_df.empty:
                if output_path.exists():
                    output_path.unlink()
            else:
                clean_df.to_csv(output_path, sep="\t", header=True, index=False)
            rows.append(
                {
                    "file": pred_path.name,
                    "raw_loops": len(frame),
                    "filtered_loops": len(clean_df),
                    "removed_loops": len(frame) - len(clean_df),
                }
            )

        summary_df = pd.DataFrame(rows)
        if summary_path is not None:
            summary_df.to_csv(summary_path, index=False)
        return summary_df


def audit_bedpe_files(
    paths: Iterable[str | os.PathLike[str]],
    filter_path: str | os.PathLike[str],
    min_dist: int = 100_000,
    max_dist: int = 1_000_000,
) -> pd.DataFrame:
    _, filter_bins = _read_filter_bins(filter_path)
    rows: list[dict[str, object]] = []

    for path_like in paths:
        path = Path(path_like)
        frame = pd.read_csv(path, sep="\t", header=0)
        frame = _coerce_bedpe_types(frame)
        anchor1_bad = [
            (chrom, int(start)) in filter_bins
            for chrom, start in zip(frame["chrom1"], frame["x1"])
        ]
        anchor2_bad = [
            (chrom, int(start)) in filter_bins
            for chrom, start in zip(frame["chrom2"], frame["y1"])
        ]
        distance = frame["y1"] - frame["x1"]
        rows.append(
            {
                "file": path.name,
                "rows": len(frame),
                "black_anchor1_rows": int(sum(anchor1_bad)),
                "black_anchor2_rows": int(sum(anchor2_bad)),
                "black_any_rows": int(
                    sum(left or right for left, right in zip(anchor1_bad, anchor2_bad))
                ),
                "non_cis_rows": int((frame["chrom1"] != frame["chrom2"]).sum()),
                "reversed_rows": int((frame["x1"] >= frame["y1"]).sum()),
                "short_rows": int((distance < min_dist).sum()),
                "long_rows": int((distance > max_dist).sum()),
            }
        )
    return pd.DataFrame(rows)


def audit_bedpe_dir(
    bedpe_dir: str | os.PathLike[str],
    filter_path: str | os.PathLike[str],
    pattern: str = "*.csv",
    min_dist: int = 100_000,
    max_dist: int = 1_000_000,
) -> pd.DataFrame:
    return audit_bedpe_files(
        sorted(Path(bedpe_dir).glob(pattern)),
        filter_path,
        min_dist=min_dist,
        max_dist=max_dist,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="VGLoop BEDPE post-processing")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--filter", required=True)
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help=(
            "Optional standalone score cutoff. Omit it for normal predict.py "
            "outputs, where the prediction threshold has already been applied."
        ),
    )
    parser.add_argument("--min-dist", type=int, default=100_000)
    parser.add_argument("--max-dist", type=int, default=1_000_000)
    parser.add_argument("--clean-output", action="store_true")
    parser.add_argument("--summary", default=None)
    parser.add_argument("--audit", default=None)
    args = parser.parse_args()

    processor = PostProcessor()
    processor.remove_invalid_loops_in_dir(
        in_dir=args.input_dir,
        out_dir=args.output_dir,
        filter_path=args.filter,
        proba_threshold=args.threshold,
        min_dist=args.min_dist,
        max_dist=args.max_dist,
        clean_output=args.clean_output,
        summary_path=args.summary,
    )

    if args.audit:
        audit_df = audit_bedpe_dir(
            args.output_dir,
            args.filter,
            min_dist=args.min_dist,
            max_dist=args.max_dist,
        )
        audit_df.to_csv(args.audit, index=False)
        if not audit_df.empty:
            print(audit_df.drop(columns=["file"]).sum(numeric_only=True).to_string())


if __name__ == "__main__":
    main()
