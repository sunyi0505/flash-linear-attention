# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Generic Ascend profiler CSV analyzer.

Parses ASCEND_PROFILER_OUTPUT under a trace directory and prints:
- op_statistic top kernels by total time
- kernel_details pipe / UB / bandwidth columns (whatever the run collected)

Op-agnostic: no fla imports. Filter by kernel name substring when needed.
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
from collections.abc import Iterable
from math import isfinite


def find_csv(trace_dir: str, filename: str) -> str:
    paths = sorted(glob.glob(os.path.join(trace_dir, "**", filename), recursive=True))
    if not paths:
        raise FileNotFoundError(f"No {filename} under {trace_dir}")
    if len(paths) != 1:
        raise ValueError(f"Multiple {filename} reports; select one exact capture directory:\n" + "\n".join(paths))
    return paths[0]


def read_report(trace_dir: str, filename: str, required: set[str]) -> tuple[str, list[dict]]:
    path = find_csv(trace_dir, filename)
    with open(path, newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing columns {sorted(missing)}: {path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Empty report: {path}")
    for row_number, row in enumerate(rows, start=2):
        if None in row or any(row[column] in (None, "") for column in required):
            raise ValueError(f"Incomplete or malformed row: {path}:{row_number}")
        for column in required & {"Duration(us)", "Total Time(us)"}:
            try:
                value = float(row[column])
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid {column}: {path}:{row_number}") from exc
            if not isfinite(value) or value < 0:
                raise ValueError(f"Invalid {column}: {path}:{row_number}")
    return path, rows


def _pick_cols(keys: Iterable[str], *needles: str) -> list[str]:
    out = []
    for c in keys:
        cl = c.lower()
        if any(n in cl for n in needles):
            out.append(c)
    return out


def _nonzero_vals(row: dict, cols: list[str]) -> dict:
    out = {}
    for c in cols:
        v = row.get(c, "")
        if v not in (None, "", "N/A"):
            out[c] = v
    return out


def summarize_op_statistic(trace_dir: str, top_k: int = 15) -> None:
    path, rows = read_report(trace_dir, "op_statistic.csv", {"OP Type", "Total Time(us)"})

    rows = sorted(rows, key=lambda row: float(row["Total Time(us)"]), reverse=True)
    print(f"\n=== op_statistic top {top_k} ({path}) ===")
    print(f"{'OP Type':<48} {'Core':<16} {'Count':>6} {'Total(us)':>12} {'Ratio%':>8}")
    for r in rows[:top_k]:
        print(
            f"{r.get('OP Type', '?'):<48} "
            f"{r.get('Core Type', '?'):<16} "
            f"{r.get('Count', '?'):>6} "
            f"{r.get('Total Time(us)', '?'):>12} "
            f"{r.get('Ratio(%)', '?'):>8}"
        )


def summarize_kernel_details(
    trace_dir: str,
    kernel_filter: str | None = None,
    top_k: int = 20,
) -> None:
    path, rows = read_report(trace_dir, "kernel_details.csv", {"Name", "Duration(us)"})

    keys = list(rows[0].keys())
    if kernel_filter:
        targets = [r for r in rows if kernel_filter in r.get("Name", "")]
        if not targets:
            raise ValueError(f"No kernel Name containing {kernel_filter!r}: {path}")
    else:
        targets = rows

    targets = sorted(targets, key=lambda row: float(row["Duration(us)"]), reverse=True)[:top_k]

    # PipeUtilization groups
    groups = {
        "Cube(MAC)": _pick_cols(keys, "mac_ratio", "cube_utilization"),
        "Vector": _pick_cols(keys, "vec_ratio"),
        "Scalar": _pick_cols(keys, "scalar_ratio", "scalar_time"),
        "MTE1": _pick_cols(keys, "mte1"),
        "MTE2": _pick_cols(keys, "mte2"),
        "MTE3": _pick_cols(keys, "mte3"),
        "Fixpipe": _pick_cols(keys, "fixpipe"),
        "UB_bw": _pick_cols(keys, "ub_"),
        "L2/cache": _pick_cols(keys, "l2", "icache"),
    }
    # Drop empty groups so output matches the metrics that were actually collected.
    groups = {k: v for k, v in groups.items() if v}

    print(f"\n=== kernel_details ({path}) ===")
    print(f"columns present: {sorted({c for cols in groups.values() for c in cols})}")
    if not groups:
        print("  (no pipe/UB metric columns; re-profile with --metrics PipeUtilization or MemoryUB)")
        print(f"  available columns: {keys}")

    for r in targets:
        name = r.get("Name", "?")
        dur = r.get("Duration(us)", "")
        core = r.get("Accelerator Core", r.get("Type", ""))
        print(f"\n  {name}  Duration={dur} us  core={core}")
        for label, cols in groups.items():
            vals = _nonzero_vals(r, cols)
            if vals:
                print(f"    {label}: {vals}")


def summarize_trace(
    trace_dir: str,
    kernel_filter: str | None = None,
    top_k: int = 20,
) -> None:
    """Print op_statistic + kernel_details summary for a profiling run."""
    if not os.path.isdir(trace_dir):
        raise FileNotFoundError(trace_dir)
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    op_path = find_csv(trace_dir, "op_statistic.csv")
    kernel_path = find_csv(trace_dir, "kernel_details.csv")
    if os.path.dirname(os.path.realpath(op_path)) != os.path.dirname(os.path.realpath(kernel_path)):
        raise ValueError(f"Reports belong to different captures; select one exact capture:\n{op_path}\n{kernel_path}")
    summarize_op_statistic(trace_dir, top_k=min(top_k, 15))
    summarize_kernel_details(trace_dir, kernel_filter=kernel_filter, top_k=top_k)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze Ascend profiler CSV outputs")
    parser.add_argument("trace_dir", help="Profiling output directory (or parent containing ASCEND_PROFILER_OUTPUT)")
    parser.add_argument("--kernel-filter", default=None, help="Substring match on kernel Name")
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args(argv)
    try:
        summarize_trace(args.trace_dir, kernel_filter=args.kernel_filter, top_k=args.top_k)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"Error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
