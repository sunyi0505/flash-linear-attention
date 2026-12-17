# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Simulate selected Ascend kernel launches from an operator-independent workload.

Provide --exec-file or --exec defining workload(), as with profile_npu.py.
The worker calls workload() once without warmup or a benchmark loop.
Use a kernel name from a real-device kernel_details.csv for the same workload.
"""

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from run_metadata import (
    add_run_arguments,
    new_manifest,
    retention_choice,
    runtime_device_info,
    save_manifest,
    software_versions,
    validate_reports,
)

REPO = Path(__file__).resolve().parents[4]


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return value


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--exec-file", type=Path, help="Python file defining workload()")
    source.add_argument("--exec", dest="exec_src", help="Inline Python defining workload()")
    parser.add_argument("--kernel-name", required=True, help="Kernel name passed to msopprof")
    parser.add_argument("--op-name", help="Exact isolated operator workload to select; never falls back to workload()")
    add_run_arguments(parser)
    parser.add_argument("--soc-version", required=True, help="Installed simulator SoC identifier, e.g. Ascend950DT_9582")
    parser.add_argument("--launch-count", type=positive, default=1,
                        help="Matching launches to collect, not workload iterations")
    parser.add_argument("--core-id", help="Core selection accepted by msopprof")
    parser.add_argument("--timeout", type=positive, default=30, help="Application timeout in minutes")
    parser.add_argument("--metrics", default="PipeUtilization", help="Comma-separated simulator metrics")
    parser.add_argument("--dump", action="store_true", help="Enable instruction dump (can be large)")
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument("--out-dir", type=Path, default=REPO / "profile" / "npu_simulations")
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--cann-env", type=Path, default=Path("/usr/local/Ascend/ascend-toolkit/set_env.sh"))
    parser.add_argument("--current-env", action="store_true", help="Use current Python and CANN environment")
    parser.add_argument("--dry-run", action="store_true", help="Print command without running or creating output")
    parser.add_argument("--snapshot-max-files", type=positive, default=5000)
    parser.add_argument("--snapshot-max-file-bytes", type=positive, default=2 * 1024 * 1024)
    parser.add_argument("--snapshot-max-total-bytes", type=positive, default=64 * 1024 * 1024)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.exec_file is not None:
        args.exec_file = args.exec_file.resolve()
        if not args.exec_file.is_file():
            parser.error(f"Workload file not found: {args.exec_file}")
    if args.device < 0 or args.launch_count > 5000 or args.timeout > 2880:
        parser.error("device must be >= 0, launch-count <= 5000, timeout <= 2880")
    metrics = set(args.metrics.split(","))
    allowed = {"PipeUtilization", "ResourceConflictRatio", "PMSampling", "Overhead"}
    if not metrics <= allowed or "PipeUtilization" not in metrics:
        parser.error("metrics must include PipeUtilization and use supported simulator metrics")
    if "950" in args.soc_version and metrics & {"PMSampling", "Overhead"}:
        parser.error("Ascend950 does not support PMSampling or Overhead")
    return args


def worker(args):
    sys.path.insert(0, str(args.repo.resolve()))
    from npu_workload import initialize_runtime, load_workload

    result_path = os.environ.get("FLA_NPU_WORKER_RESULT")
    result = {"status": "running", "runtime_device": None, "software_versions": software_versions()}

    def save_result():
        if result_path:
            Path(result_path).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    save_result()
    try:
        torch = initialize_runtime(args.seed, args.device, args.visible_devices)
        result["runtime_device"] = runtime_device_info(torch)
        save_result()
        workload = load_workload(args.exec_file, args.exec_src, args.op_name)
        torch.npu.synchronize()
        print(
            f"Running workload once: operator={args.op_name or '(default)'}, source={args.exec_file or '(inline)'}",
            flush=True,
        )
        # each extra matching launch can trigger expensive simulation
        workload()
        torch.npu.synchronize()
        result["status"] = "completed"
        save_result()
        print("Workload finished.", flush=True)
    except BaseException as exc:
        result.update(status="failed", error=str(exc))
        save_result()
        raise


def snapshot_python_sources(args, workload_source: str) -> dict:
    root = args.repo.resolve()
    snapshot = {
        "version": 1,
        "source_root": str(root),
        "limits": {
            "files": args.snapshot_max_files,
            "file_bytes": args.snapshot_max_file_bytes,
            "total_bytes": args.snapshot_max_total_bytes,
        },
        "files": {},
        "total_source_bytes": 0,
        "skipped": {},
        "file_limit_reached": False,
    }

    def add_source(name, data):
        reason = None
        if len(data) > args.snapshot_max_file_bytes:
            reason = "file_too_large"
        elif snapshot["total_source_bytes"] + len(data) > args.snapshot_max_total_bytes:
            reason = "total_bytes_limit"
        try:
            text = data.decode("utf-8") if reason is None else None
        except UnicodeDecodeError:
            reason = "not_utf8"
        if reason:
            snapshot["skipped"][reason] = snapshot["skipped"].get(reason, 0) + 1
            return
        snapshot["files"][name] = {"source": text, "sha256": hashlib.sha256(data).hexdigest()}
        snapshot["total_source_bytes"] += len(data)

    workload_name = str(args.exec_file.resolve()) if args.exec_file else "<--exec>"
    add_source(workload_name, workload_source.encode("utf-8"))
    excluded = {".git", ".triton", ".venv", "venv", "__pycache__", "node_modules", "build", "dist", "triton-dump"}

    def walk_error(error):
        snapshot["skipped"]["unreadable"] = snapshot["skipped"].get("unreadable", 0) + 1

    for directory, dirs, files in os.walk(root, onerror=walk_error):
        parent = Path(directory)
        dirs[:] = sorted(
            name for name in dirs
            if name not in excluded and not (parent / name).is_symlink()
            and (parent / name).resolve() != args.out_dir.resolve()
        )
        for name in sorted(files):
            path = parent / name
            if path.suffix != ".py" or path.is_symlink() or str(path) in snapshot["files"]:
                continue
            if len(snapshot["files"]) >= args.snapshot_max_files:
                snapshot["file_limit_reached"] = True
                return snapshot
            try:
                with path.open("rb") as source:
                    data = source.read(args.snapshot_max_file_bytes + 1)
                add_source(str(path), data)
            except OSError:
                walk_error(None)
    return snapshot


def main():
    args = arguments()
    if args.worker:
        worker(args)
        return 0
    if not (args.repo.resolve() / "fla").is_dir():
        raise FileNotFoundError(f"FLA source not found: {args.repo}")
    python = Path(sys.executable) if args.current_env else args.python.resolve()
    if not python.is_file():
        raise FileNotFoundError(f"Python not found: {python}")
    if not args.current_env and not args.cann_env.is_file():
        raise FileNotFoundError(f"CANN environment not found: {args.cann_env}")
    if not args.dry_run:
        args.keep_artifacts = retention_choice(args.keep_artifacts)
    run_dir = args.out_dir.resolve() / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    command = [
        "msopprof", "simulator", "--output", str(run_dir),
        "--kernel-name", args.kernel_name, "--launch-count", str(args.launch_count),
        "--soc-version", args.soc_version, "--aic-metrics", args.metrics,
        "--timeout", str(args.timeout), "--dump", str(args.dump).lower(),
    ]
    if args.core_id is not None:
        command += ["--core-id", args.core_id]
    command += [str(python), str(Path(__file__).resolve()), "--worker", *sys.argv[1:]]
    env = os.environ.copy()
    env["PATH"] = str(python.parent) + os.pathsep + env.get("PATH", "")
    env["PYTHONUNBUFFERED"] = "1"
    env["FLA_NPU_WORKER_RESULT"] = str(run_dir / "worker-result.json")
    debug_env = {
        "TRITON_CACHE_DIR": str(run_dir / "triton-cache"),
        "TRITON_DISABLE_LINE_INFO": "0",
        "TRITON_DEBUG": "1",
        "TRITON_KERNEL_DUMP": "1",
        "TRITON_DUMP_DIR": str(run_dir / "triton-dump"),
        "TRITON_ALWAYS_COMPILE": "1",
    }
    env.update(debug_env)
    env.pop("USE_IR_LOC", None)
    if args.visible_devices is not None:
        env["ASCEND_RT_VISIBLE_DEVICES"] = args.visible_devices
    if args.current_env:
        if not args.dry_run and not shutil.which("msopprof", path=env["PATH"]):
            raise FileNotFoundError("msopprof not on PATH; source CANN set_env.sh first")
        invocation = command
    else:
        invocation = [
            "/bin/bash", "-c", 'source "$1" && shift && exec "$@"', "simulate_npu",
            str(args.cann_env.resolve()), "/usr/bin/env", "-u", "USE_IR_LOC",
            *(f"{key}={value}" for key, value in debug_env.items()), *command,
        ]
    print(f"ASCEND_RT_VISIBLE_DEVICES={env.get('ASCEND_RT_VISIBLE_DEVICES', '(inherited default)')}")
    for key, value in debug_env.items():
        print(f"{key}={value}")
    print("USE_IR_LOC=(unset)")
    print(f"Operator: {args.op_name or '(default workload)'}; capture kernel: {args.kernel_name}")
    print("Command: " + shlex.join(invocation), flush=True)
    print("One workload call; setup and JIT/autotuning may produce extra matching launches.", flush=True)
    print("Debug may change device assertions and execution; simulator cycles are not non-debug hardware latency.")
    retention = args.keep_artifacts if args.keep_artifacts is not None else "(ask at collection)"
    print(f"Keep artifacts after optimization: {retention}")
    if args.dry_run:
        return 0
    workload_source = args.exec_file.read_text(encoding="utf-8") if args.exec_file is not None else args.exec_src
    run_dir.mkdir(parents=True)
    (run_dir / "triton-dump").mkdir()
    metadata_args = vars(args).copy()
    for key in ("repo", "keep_artifacts", "task_id", "role", "visible_devices"):
        metadata_args.pop(key, None)
    metadata = new_manifest(
        "fla-ascend-simulation",
        run_dir,
        repo=args.repo,
        source=workload_source,
        keep_artifacts=args.keep_artifacts,
        task_id=args.task_id,
        role=args.role,
        **metadata_args,
    )
    metadata.update(command=command, invocation=invocation, visible_devices=env.get("ASCEND_RT_VISIBLE_DEVICES"),
                    debug_environment=debug_env, unset_environment=["USE_IR_LOC"], expected_kernel=args.kernel_name)
    metadata["paths"].update({name: str(run_dir / filename) for name, filename in {
        "workload_source": "workload_source.py", "source_snapshot": "python-sources.json", "log": "simulator.log",
        "worker_result": "worker-result.json", "triton_dump": "triton-dump", "triton_cache": "triton-cache",
    }.items()})
    save_manifest(metadata)
    print(f"Results: {run_dir}\nLog: {run_dir / 'simulator.log'}", flush=True)
    if not args.keep_artifacts:
        print("Cleanup pending: retain this run for analysis; delete it only after optimization finishes.", flush=True)
    try:
        (run_dir / "workload_source.py").write_text(workload_source, encoding="utf-8")
        snapshot = snapshot_python_sources(args, workload_source)
        (run_dir / "python-sources.json").write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
        print(f"Source snapshot: {len(snapshot['files'])} files; {snapshot['total_source_bytes']} bytes; "
              f"skipped={snapshot['skipped']}; file_limit_reached={snapshot['file_limit_reached']}", flush=True)
        failed = False
        with (run_dir / "simulator.log").open("w") as log:
            process = subprocess.Popen(
                invocation,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
                if any(marker in line for marker in (
                    "[ERROR]", "Error: Initialize:", "Child process exited with return value",
                    "Profiling results are empty", "No profiling data matched",
                )):
                    failed = True
            code = process.wait()
        metadata["collector_exit_code"] = code
        code = finalize_collection(metadata, code, failed)
        if code:
            print(f"msopprof collection failed (exit {code}); inspect {run_dir / 'metadata.json'}", file=sys.stderr)
        else:
            print(f"Reports validated under {run_dir}; verify expected kernel specialization manually.")
        return code
    except BaseException as exc:
        metadata["report_validation"] = validate_reports(run_dir, simulation=True)
        save_manifest(metadata, status="failed", error=exc)
        raise


def finalize_collection(metadata, code, failed=False):
    run_dir = Path(metadata["run_dir"])
    try:
        result = json.loads((run_dir / "worker-result.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        result = {}
    if not isinstance(result, dict):
        result = {}
    metadata["worker_status"] = result.get("status", "unavailable")
    metadata["runtime_device"] = result.get("runtime_device")
    if result.get("software_versions"):
        metadata["software_versions"] = result["software_versions"]
    metadata["report_validation"] = validate_reports(run_dir, simulation=True)
    if code or failed or result.get("status") != "completed" or metadata["report_validation"]["status"] != "passed":
        save_manifest(metadata, status="failed", error="Collector errors, incomplete worker, or missing nonempty reports")
        return code or 1
    save_manifest(metadata, status="completed")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"Error: {exc}") from exc
