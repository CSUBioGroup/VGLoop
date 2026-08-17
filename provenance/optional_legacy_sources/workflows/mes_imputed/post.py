#!/usr/bin/env python3
"""Post-processing utilities for VGLoop loop predictions.

This version intentionally avoids PyRanges for blacklist filtering.  The
scGSLoop/SnapHiC-style region-filter files are 10 kb bins, so the benchmark
rule is exact removal of any loop whose first or second anchor bin start is in
the filter list.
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


def _coerce_bedpe_types(df: pd.DataFrame) -> pd.DataFrame:
    missing = [col for col in BEDPE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required BEDPE columns: {missing}")

    df = df[BEDPE_COLUMNS].copy()
    for col in COORD_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="raise").astype("int64")
    df["proba"] = pd.to_numeric(df["proba"], errors="raise")
    df["chrom1"] = df["chrom1"].astype(str)
    df["chrom2"] = df["chrom2"].astype(str)
    return df


def up_lower_tria_vote(df: pd.DataFrame) -> pd.DataFrame:
    """Canonicalize cis loop order and average duplicated upper/lower calls."""
    if df.empty:
        return df

    df = _coerce_bedpe_types(df)
    df = df[df["chrom1"] == df["chrom2"]].copy()

    reverse_mask = df["x1"] > df["y1"]
    df.loc[reverse_mask, ["x1", "y1"]] = df.loc[reverse_mask, ["y1", "x1"]].to_numpy()
    df.loc[reverse_mask, ["x2", "y2"]] = df.loc[reverse_mask, ["y2", "x2"]].to_numpy()

    return df.groupby(GROUP_COLUMNS, as_index=False)["proba"].mean()


def remove_short_distance_loops(
    df: pd.DataFrame,
    min_dist: int = 100_000,
    max_dist: int = 1_000_000,
) -> pd.DataFrame:
    """Keep cis loops whose anchor-start distance is within [min_dist, max_dist]."""
    if df.empty:
        return df

    df = _coerce_bedpe_types(df)
    df = df[df["chrom1"] == df["chrom2"]].copy()
    dist = df["y1"] - df["x1"]
    return df[(dist >= min_dist) & (dist <= max_dist)].copy()


def deduplicate_bedpe_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    return (
        _coerce_bedpe_types(df)
        .groupby(GROUP_COLUMNS, as_index=False)["proba"]
        .mean()
        .sort_values("proba", ascending=False)
        .reset_index(drop=True)
    )


def deduplicate_bedpe_dir(bedpe_dir: str | os.PathLike[str]) -> None:
    bedpe_paths = glob.glob(os.path.join(os.fspath(bedpe_dir), "*.csv"))
    for bedpe_path in tqdm(bedpe_paths, desc="Deduplicating files"):
        try:
            df = pd.read_csv(bedpe_path, sep="\t", header=0)
            if df.empty:
                continue
            deduplicate_bedpe_df(df).to_csv(bedpe_path, sep="\t", header=True, index=False)
        except Exception as exc:  # pragma: no cover - batch diagnostics
            print(f"Error deduplicating {bedpe_path}: {exc}")


def clean_output_dir(out_dir: str | os.PathLike[str]) -> None:
    path = Path(out_dir)
    path.mkdir(parents=True, exist_ok=True)
    for csv_path in path.glob("*.csv"):
        csv_path.unlink()
    for summary_path in path.glob("*_summary*.csv"):
        summary_path.unlink()


def read_region_filter_bins(
    filter_path: str | os.PathLike[str],
) -> tuple[pd.DataFrame, set[tuple[str, int]]]:
    """Read every interval listed in a SnapHiC/scGSLoop region-filter BED."""
    raw = pd.read_csv(filter_path, sep="\t", header=None, comment="#")
    if raw.shape[1] < 3:
        raise ValueError(f"Region filter must have at least 3 columns: {filter_path}")

    filter_df = raw.iloc[:, :3].copy()
    filter_df.columns = ["chrom", "start", "end"]
    filter_df["chrom"] = filter_df["chrom"].astype(str)
    filter_df["start"] = pd.to_numeric(filter_df["start"], errors="raise").astype("int64")
    filter_df["end"] = pd.to_numeric(filter_df["end"], errors="raise").astype("int64")
    filter_df = filter_df.drop_duplicates().reset_index(drop=True)
    filter_bins = set(zip(filter_df["chrom"], filter_df["start"]))
    return filter_df, filter_bins


class PostProcessor:
    def __init__(self) -> None:
        self.filter_bins: set[tuple[str, int]] | None = None
        self.filter_df: pd.DataFrame | None = None

    def read_filter_file(self, filter_path: str | os.PathLike[str]) -> None:
        print(f"Reading filter regions from {filter_path}...")
        self.filter_df, self.filter_bins = read_region_filter_bins(filter_path)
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

        if df.empty:
            return _coerce_bedpe_types(df)

        clean_df = up_lower_tria_vote(df)
        clean_df = remove_short_distance_loops(clean_df, min_dist=min_dist, max_dist=max_dist)

        if proba_threshold is not None:
            clean_df = clean_df[clean_df["proba"] > proba_threshold].copy()

        if clean_df.empty:
            return clean_df

        anchor1 = list(zip(clean_df["chrom1"], clean_df["x1"].astype(int)))
        anchor2 = list(zip(clean_df["chrom2"], clean_df["y1"].astype(int)))
        bad_mask = pd.Series(
            [a1 in self.filter_bins or a2 in self.filter_bins for a1, a2 in zip(anchor1, anchor2)],
            index=clean_df.index,
        )
        clean_df = clean_df.loc[~bad_mask].copy()
        return deduplicate_bedpe_df(clean_df)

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

        in_dir = Path(in_dir)
        out_dir = Path(out_dir)
        if clean_output:
            clean_output_dir(out_dir)
        else:
            out_dir.mkdir(parents=True, exist_ok=True)

        rows: list[dict[str, object]] = []
        cell_pred_paths = sorted(in_dir.glob("*.csv"))
        for pred_path in tqdm(cell_pred_paths, desc="Blacklist-filtering files"):
            try:
                df = pd.read_csv(pred_path, header=0, sep="\t")
                raw_count = len(df)
                clean_df = self.remove_invalid_loops(
                    df,
                    proba_threshold=proba_threshold,
                    min_dist=min_dist,
                    max_dist=max_dist,
                )

                output_path = out_dir / pred_path.name
                if clean_df.empty:
                    if output_path.exists():
                        output_path.unlink()
                else:
                    clean_df.to_csv(output_path, sep="\t", header=True, index=False)

                rows.append(
                    {
                        "file": pred_path.name,
                        "raw_loops": raw_count,
                        "filtered_loops": len(clean_df),
                        "removed_loops": raw_count - len(clean_df),
                    }
                )
            except Exception as exc:  # pragma: no cover - batch diagnostics
                print(f"\nError processing {pred_path.name} for blacklist filtering: {exc}")
                raise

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
    _, filter_bins = read_region_filter_bins(filter_path)

    rows: list[dict[str, object]] = []
    for path_like in paths:
        path = Path(path_like)
        df = pd.read_csv(path, sep="\t", header=0)
        if df.empty:
            rows.append(
                {
                    "file": path.name,
                    "rows": 0,
                    "black_anchor1_rows": 0,
                    "black_anchor2_rows": 0,
                    "black_any_rows": 0,
                    "non_cis_rows": 0,
                    "reversed_rows": 0,
                    "short_rows": 0,
                    "long_rows": 0,
                }
            )
            continue

        df = _coerce_bedpe_types(df)
        a1 = [(chrom, int(start)) in filter_bins for chrom, start in zip(df["chrom1"], df["x1"])]
        a2 = [(chrom, int(start)) in filter_bins for chrom, start in zip(df["chrom2"], df["y1"])]
        dist = df["y1"] - df["x1"]
        rows.append(
            {
                "file": path.name,
                "rows": len(df),
                "black_anchor1_rows": int(sum(a1)),
                "black_anchor2_rows": int(sum(a2)),
                "black_any_rows": int(sum(x or y for x, y in zip(a1, a2))),
                "non_cis_rows": int((df["chrom1"] != df["chrom2"]).sum()),
                "reversed_rows": int((df["x1"] >= df["y1"]).sum()),
                "short_rows": int((dist < min_dist).sum()),
                "long_rows": int((dist > max_dist).sum()),
            }
        )
    return pd.DataFrame(rows)


def audit_bedpe_dir(
    bedpe_dir: str | os.PathLike[str],
    filter_path: str | os.PathLike[str],
    pattern: str = "*.csv",
) -> pd.DataFrame:
    return audit_bedpe_files(sorted(Path(bedpe_dir).glob(pattern)), filter_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="VGLoop BEDPE post-processing")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--filter", required=True)
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional standalone score cutoff. Omit it when predict.py has already applied the prediction threshold.",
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
        audit_df = audit_bedpe_dir(args.output_dir, args.filter)
        audit_df.to_csv(args.audit, index=False)
        total = audit_df.drop(columns=["file"]).sum(numeric_only=True)
        print(total.to_string())


if __name__ == "__main__":
    main()
