# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Shared, CPU-importable provenance and validation for Ascend collections."""

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
from importlib import metadata as package_metadata
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]


def add_run_arguments(parser):
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", type=int, default=0, help="Logical NPU index after visibility filtering")
    parser.add_argument("--visible-devices", help="Set ASCEND_RT_VISIBLE_DEVICES before runtime imports; otherwise inherit")
    parser.add_argument("--task-id", help="Optimization task identifier shared across related runs")
    parser.add_argument("--role", default="baseline", help="Run role, e.g. baseline, candidate, or validation")
    parser.add_argument(
        "--keep-artifacts",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Saved task policy; omission prompts, --no-keep-artifacts defers deletion until optimization ends",
    )


def retention_choice(keep_artifacts):
    if keep_artifacts is not None:
        return keep_artifacts
    while True:
        try:
            answer = input("Keep intermediate artifacts after optimization finishes? [yes/no]: ").strip().lower()
        except EOFError as exc:
            raise ValueError("Retention choice required; provide --keep-artifacts or --no-keep-artifacts") from exc
        if answer in {"yes", "y", "no", "n"}:
            return answer in {"yes", "y"}
        print("Please answer yes or no; no default is assumed.")


def software_versions():
    versions = {"python": platform.python_version(), "cann": os.getenv("CANN_VERSION") or os.getenv("ASCEND_TOOLKIT_VERSION")}
    for name in ("torch", "torch-npu", "triton", "triton-ascend"):
        try:
            versions[name] = package_metadata.version(name)
        except package_metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def new_manifest(kind, run_dir, repo=REPO, source=None, keep_artifacts=True, task_id=None, role="baseline", **extra):
    run_dir, repo = Path(run_dir).resolve(), Path(repo).resolve()
    git = {"revision": None, "dirty": None}
    try:
        git["revision"] = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True, timeout=10,
        ).strip()
        git["dirty"] = bool(subprocess.check_output(
            ["git", "-C", str(repo), "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True, timeout=10,
        ).strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return {
        **extra,
        "schema_version": 1,
        "artifact_kind": kind,
        "run_dir": str(run_dir),
        "repo": str(repo),
        "keep_artifacts": keep_artifacts,
        "cleanup_after_optimization": keep_artifacts is False,
        "task_id": task_id or run_dir.name,
        "role": role,
        "workload_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest() if source is not None else None,
        "git": git,
        "software_versions": software_versions(),
        "runtime_device": None,
        "status": "running",
        "report_validation": {"status": "pending", "paths": []},
        "paths": {"metadata": str(run_dir / "metadata.json")},
    }


def save_manifest(manifest, status=None, error=None):
    if status is not None:
        manifest["status"] = status
    if error is not None:
        manifest["error"] = str(error)
    path = Path(manifest["run_dir"]) / "metadata.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def runtime_device_info(torch):
    info = {"visible_devices": os.getenv("ASCEND_RT_VISIBLE_DEVICES")}
    for key, getter in (("logical_index", "current_device"), ("name", "get_device_name"),
                        ("properties", "get_device_properties")):
        try:
            value = getattr(torch.npu, getter)()
            info[key] = value if isinstance(value, (int, str)) else str(value)
        except Exception as exc:
            info[key + "_error"] = str(exc)
    return info


def nonempty_csv(path):
    try:
        with path.open(newline="", encoding="utf-8-sig") as source:
            rows = csv.reader(source)
            header = next(rows, [])
            return any(cell.strip() for cell in header) and any(any(cell.strip() for cell in row) for row in rows)
    except (OSError, UnicodeError, csv.Error):
        return False


def validate_reports(run_dir, simulation=False):
    """Validate report presence and data rows, without guessing specialization name encodings."""
    root = Path(run_dir).resolve()
    patterns = {"kernel_details": "kernel_details.csv"}
    if simulation:
        patterns = {"source": "*_code_exe.csv", "instruction": "*_instr_exe.csv"}
    discovered = {key: sorted(path for path in root.rglob(pattern) if path.is_file()) for key, pattern in patterns.items()}
    groups = {key: [str(path.resolve()) for path in paths if nonempty_csv(path)] for key, paths in discovered.items()}
    invalid_paths = [str(path.resolve()) for key, paths in discovered.items() for path in paths
                     if str(path.resolve()) not in groups[key]]
    missing = [key for key, paths in groups.items() if not paths]
    captures = {}
    if simulation:
        for directory in sorted(path for path in root.rglob("simulator") if path.is_dir()):
            reports = {key: [path for path in paths if directory in Path(path).parents] for key, paths in groups.items()}
            capture_missing = [key for key, paths in reports.items() if not paths]
            captures[str(directory.resolve())] = {"reports": reports, "missing": capture_missing}
    return {
        "status": "failed" if missing or any(capture["missing"] for capture in captures.values()) else "passed",
        "method": "nonempty CSV header and data row; known report suffixes, independent of msopprof directory version",
        "reports": groups,
        "paths": [path for paths in groups.values() for path in paths],
        "invalid_paths": invalid_paths,
        "captures": captures,
        "missing": missing,
        "kernel_specialization": "not_automatically_validated" if simulation else "not_applicable",
    }
