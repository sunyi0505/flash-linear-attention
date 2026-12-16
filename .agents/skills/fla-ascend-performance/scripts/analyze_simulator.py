# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Aggregate simulator source-line cycles for one OPPROF capture, without FLA imports.

Outputs every reported source location by default, grouped by core type.
Summed source cycles are attributed work, not kernel elapsed cycles or latency.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path


def analyze_source_cycles(capture: Path, sources: Path | None = None) -> dict:
    simulator = capture if capture.name == "simulator" else capture / "simulator"
    if not simulator.is_dir():
        raise ValueError("Pass one exact OPPROF capture directory or its simulator directory")
    reports = sorted(simulator.glob("*/*_code_exe.csv"))
    if not reports:
        raise ValueError(f"No per-core source reports under {simulator}")
    snapshot_path = sources if sources is not None else simulator.parent.parent / "python-sources.json"
    if sources is not None or snapshot_path.is_file():
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
        if snapshot.get("version") != 1 or not isinstance(snapshot.get("files"), dict):
            raise ValueError(f"Unsupported Python source snapshot: {snapshot_path}")
    else:
        snapshot = None
    source_lines = {}
    groups = {}
    totals = defaultdict(int)
    for report in reports:
        core = report.parent.name
        core_type = core.rsplit(".", 1)[-1].rstrip("0123456789")
        with report.open(newline="", encoding="utf-8-sig") as source:
            reader = csv.DictReader(source)
            if not {"code", "cycles", "call_count"} <= set(reader.fieldnames or []):
                raise ValueError(f"Missing code/cycles/call_count columns: {report}")
            for line_number, row in enumerate(reader, start=2):
                try:
                    code = row["code"].strip()
                    cycles = int(row["cycles"])
                    calls = int(row["call_count"])
                    if not code or cycles < 0 or calls < 0:
                        raise ValueError("empty source location or negative count")
                except (ValueError, TypeError, AttributeError) as exc:
                    raise ValueError(f"Invalid source statistics: {report}:{line_number}: {exc}") from exc
                key = (core_type, code)
                if key not in groups:
                    filename, _, suffix = code.rpartition(":")
                    mapped = filename.endswith(".py") and suffix.isdigit() and int(suffix) > 0
                    source_text = None
                    status = "unmapped"
                    if mapped:
                        status = "snapshot_missing" if snapshot is None else "not_in_snapshot"
                        if snapshot is not None:
                            source_key = filename if Path(filename).is_absolute() else str(
                                Path(snapshot["source_root"]) / filename)
                            saved = snapshot["files"].get(source_key)
                            if saved is not None:
                                if source_key not in source_lines:
                                    source_lines[source_key] = saved["source"].splitlines()
                                lines = source_lines[source_key]
                                status = "line_out_of_range"
                                if int(suffix) <= len(lines):
                                    source_text = lines[int(suffix) - 1]
                                    status = "available"
                    groups[key] = {
                        "core_type": core_type,
                        "code": code,
                        "mapped": mapped,
                        "source_status": status,
                        "source": source_text,
                        "total_cycles": 0,
                        "call_count": 0,
                        "per_core_cycles": defaultdict(int),
                    }
                entry = groups[key]
                entry["total_cycles"] += cycles
                entry["call_count"] += calls
                entry["per_core_cycles"][core] += cycles
                totals[core_type] += cycles
    if not groups:
        raise ValueError(f"Source reports contain no data: {simulator}")
    rows = []
    for entry in groups.values():
        cycles = entry["total_cycles"]
        calls = entry["call_count"]
        entry["cycles_pct"] = 100 * cycles / totals[entry["core_type"]] if totals[entry["core_type"]] else 0.0
        entry["cycles_per_call"] = cycles / calls if calls else None
        entry["per_core_cycles"] = dict(sorted(entry["per_core_cycles"].items()))
        entry["max_core_cycles"] = max(entry["per_core_cycles"].values())
        entry["core_count"] = len(entry["per_core_cycles"])
        rows.append(entry)
    rows.sort(key=lambda row: (row["core_type"], -row["total_cycles"], row["code"]))
    return {
        "simulator": str(simulator.resolve()),
        "reports": [str(report.resolve()) for report in reports],
        "source_snapshot": str(snapshot_path.resolve()) if snapshot is not None else None,
        "attributed_cycles_by_core_type": dict(totals),
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="One OPPROF capture directory or its simulator directory")
    parser.add_argument("--json", action="store_true", help="Emit full provenance and row data as JSON instead of CSV")
    parser.add_argument("--sources", type=Path, help="Python snapshot JSON (default: capture task's python-sources.json)")
    args = parser.parse_args()
    try:
        result = analyze_source_cycles(args.capture.resolve(), args.sources)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"Error: {exc}\n")
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Reports: {len(result['reports'])}; source rows: {len(result['rows'])}", file=sys.stderr)
        print("Cycles are summed attributed work within each core type, not kernel elapsed cycles.", file=sys.stderr)
        fields = [
            "core_type", "code", "mapped", "total_cycles", "cycles_pct", "call_count",
            "cycles_per_call", "max_core_cycles", "core_count", "per_core_cycles",
            "source_status", "source",
        ]
        writer = csv.DictWriter(sys.stdout, fieldnames=fields)
        writer.writeheader()
        for row in result["rows"]:
            writer.writerow({**row, "per_core_cycles": json.dumps(row["per_core_cycles"], sort_keys=True)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
