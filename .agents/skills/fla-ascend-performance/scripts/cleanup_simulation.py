# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Delete explicitly selected profiling or simulation runs authorized for cleanup after optimization."""

import argparse
import json
import shutil
from pathlib import Path


def cleanup_runs(runs: list[Path]) -> None:
    validated = []
    for run in runs:
        if any(part.is_symlink() for part in (run, *run.parents)):
            raise ValueError(f"Refusing symlink run directory: {run}")
        path = run.resolve()
        metadata_path = path / "metadata.json"
        if metadata_path.is_symlink():
            raise ValueError(f"Refusing symlink metadata: {metadata_path}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        kind = metadata.get("artifact_kind")
        valid_name = ((kind == "fla-ascend-simulation" and path.name.startswith("run_"))
                      or (kind == "fla-ascend-profiling" and "_profiling_" in path.name))
        if not valid_name or metadata.get("run_dir") != str(path):
            raise ValueError(f"Not a recorded collection task directory: {path}")
        if metadata.get("keep_artifacts") is not False or metadata.get("cleanup_after_optimization") is not True:
            raise ValueError(f"Run is not authorized for cleanup: {path}")
        if metadata.get("status") == "running" or (kind == "fla-ascend-profiling"
                                                   and metadata.get("status") not in {"completed", "failed"}):
            raise ValueError(f"Collection is still running: {path}")
        repo = Path(metadata["repo"]).resolve()
        if path == repo or path in repo.parents:
            raise ValueError(f"Refusing to delete the source repository or an ancestor: {path}")
        if any(path in other.parents or other in path.parents for other in validated):
            raise ValueError(f"Refusing overlapping run directories: {path}")
        if path not in validated:
            validated.append(path)
    for path in validated:
        shutil.rmtree(path)
        print(f"Deleted intermediate artifacts: {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="Exact run directories, never their shared parent")
    parser.add_argument("--optimization-finished", action="store_true", help="Confirm analysis and validation have finished")
    args = parser.parse_args()
    if not args.optimization_finished:
        parser.error("Cleanup is deferred until optimization ends; --optimization-finished is required")
    try:
        cleanup_runs(args.runs)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
