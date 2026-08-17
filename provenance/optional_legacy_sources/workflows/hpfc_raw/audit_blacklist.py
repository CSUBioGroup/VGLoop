#!/usr/bin/env python3
"""Audit filtered VGLoop BEDPE files for region-filter and distance residues."""

from __future__ import annotations

import argparse

from post import audit_bedpe_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit VGLoop post-processing")
    parser.add_argument("bedpe_dir")
    parser.add_argument("--filter", required=True)
    parser.add_argument("--pattern", default="*.csv")
    parser.add_argument("--min-dist", type=int, default=100_000)
    parser.add_argument("--max-dist", type=int, default=1_000_000)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    audit_df = audit_bedpe_dir(
        args.bedpe_dir,
        args.filter,
        pattern=args.pattern,
        min_dist=args.min_dist,
        max_dist=args.max_dist,
    )
    if args.out:
        audit_df.to_csv(args.out, index=False)
    if not audit_df.empty:
        print(audit_df.drop(columns=["file"]).sum(numeric_only=True).to_string())


if __name__ == "__main__":
    main()
