# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Generic Ascend NPU profiling collector.

Op-agnostic: wrap any callable that runs the workload (fwd / bwd / both).
Does not import fla or any specific operator.

Examples
--------
# As a library
from profile_npu import profile_callable

def workload():
    y = op(x)
    y.backward(dy)

trace_dir = profile_callable(workload, name="my_op", aic_metrics="PipeUtilization")

# CLI (inline python defining `workload`)
python profile_npu.py --name my_op --metrics PipeUtilization --exec '
import torch
from my_mod import op
from fla.utils import device
x = torch.randn(1024, 1024, device=device, dtype=torch.bfloat16, requires_grad=True)
dy = torch.ones_like(x)
def workload():
    y = op(x); y.backward(dy)
'
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

from run_metadata import (
    REPO,
    add_run_arguments,
    new_manifest,
    retention_choice,
    runtime_device_info,
    save_manifest,
    validate_reports,
)


def _resolve_aic_metrics(name: str):
    import torch_npu

    metrics = torch_npu.profiler.AiCMetrics
    aliases = {
        "pipe": "PipeUtilization",
        "pipeutilization": "PipeUtilization",
        "ub": "MemoryUB",
        "memoryub": "MemoryUB",
        "memory": "Memory",
        "l2": "L2Cache",
        "l2cache": "L2Cache",
        "arith": "ArithmeticUtilization",
        "arithmeticutilization": "ArithmeticUtilization",
        "memaccess": "MemoryAccess",
        "memoryaccess": "MemoryAccess",
        "memoryl0": "MemoryL0",
        "conflict": "ResourceConflictRatio",
        "resourceconflictratio": "ResourceConflictRatio",
        "none": "AiCoreNone",
        "aicorenone": "AiCoreNone",
    }
    key = name.replace("_", "").replace("-", "").lower()
    attr = aliases.get(key, name)
    if not hasattr(metrics, attr):
        available = [x for x in dir(metrics) if not x.startswith("_")]
        raise ValueError(f"Unknown aic_metrics={name!r}. Available: {available}")
    return getattr(metrics, attr)


def _collect_profile(
    fn: Callable[[], None],
    *,
    name: str = "npu_op",
    out_dir: str | None = None,
    aic_metrics: str = "PipeUtilization",
    profiler_level: str = "Level1",
    wait: int = 0,
    warmup: int = 1,
    active: int = 1,
    repeat: int = 1,
    skip_first: int = 0,
    steps: int | None = None,
    record_shapes: bool = True,
    with_modules: bool = True,
    trace_dir: str | None = None,
) -> str:
    """Run ``fn`` under torch_npu.profiler and return the trace directory.

    Schedule semantics (torch_npu): for each repeat, the profiler advances
    wait → warmup → active steps. Call ``prof.step()`` once per iteration.
    Default loop count is ``(wait + warmup + active) * repeat`` (plus skip_first).
    """
    import torch
    import torch_npu

    if out_dir is None:
        out_dir = os.getcwd()
    os.makedirs(out_dir, exist_ok=True)
    trace_dir = trace_dir or os.path.join(out_dir, f"{name}_profiling_{time.time()}")

    level = getattr(torch_npu.profiler.ProfilerLevel, profiler_level)
    metrics = _resolve_aic_metrics(aic_metrics)
    if steps is None:
        steps = skip_first + (wait + warmup + active) * repeat

    experimental_config = torch_npu.profiler._ExperimentalConfig(
        profiler_level=level,
        aic_metrics=metrics,
    )

    # drain input preparation before the collection window opens
    torch.npu.synchronize()
    with torch_npu.profiler.profile(
        activities=[
            torch_npu.profiler.ProfilerActivity.CPU,
            torch_npu.profiler.ProfilerActivity.NPU,
        ],
        schedule=torch_npu.profiler.schedule(
            wait=wait,
            warmup=warmup,
            active=active,
            repeat=repeat,
            skip_first=skip_first,
        ),
        experimental_config=experimental_config,
        record_shapes=record_shapes,
        with_modules=with_modules,
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(trace_dir),
    ) as prof:
        for _ in range(steps):
            fn()
            torch.npu.synchronize()
            prof.step()

    print(f"[profile_npu] trace written to {trace_dir}")
    print(f"[profile_npu] aic_metrics={aic_metrics} level={profiler_level} steps={steps}")
    return trace_dir


def profile_callable(
    fn: Callable[[], None],
    *,
    name: str = "npu_op",
    out_dir: str | None = None,
    aic_metrics: str = "PipeUtilization",
    profiler_level: str = "Level1",
    wait: int = 0,
    warmup: int = 1,
    active: int = 1,
    repeat: int = 1,
    skip_first: int = 0,
    steps: int | None = None,
    record_shapes: bool = True,
    with_modules: bool = True,
    trace_dir: str | None = None,
    metadata: dict | None = None,
) -> str:
    """Profile a callable without retention prompts; library runs retain artifacts by default.

    Existing schedule and return semantics are unchanged. CSV availability is recorded,
    but only the CLI requires nonempty kernel reports to consider collection successful.
    """
    trace_dir = trace_dir or str(Path(out_dir or os.getcwd()) / f"{name}_profiling_{time.time()}")
    path = Path(trace_dir).resolve()
    path.mkdir(parents=True, exist_ok=True)
    manifest = metadata if metadata is not None else new_manifest("fla-ascend-profiling", path)
    manifest["paths"]["trace"] = str(path)
    manifest["profiler"] = {
        "name": name, "aic_metrics": aic_metrics, "level": profiler_level,
        "wait": wait, "warmup": warmup, "active": active, "repeat": repeat, "skip_first": skip_first,
        "steps": steps if steps is not None else skip_first + (wait + warmup + active) * repeat,
        "record_shapes": record_shapes, "with_modules": with_modules,
    }
    save_manifest(manifest)
    try:
        import torch

        manifest["runtime_device"] = runtime_device_info(torch)
        save_manifest(manifest)
        result = _collect_profile(
            fn,
            name=name,
            out_dir=out_dir,
            aic_metrics=aic_metrics,
            profiler_level=profiler_level,
            wait=wait,
            warmup=warmup,
            active=active,
            repeat=repeat,
            skip_first=skip_first,
            steps=steps,
            record_shapes=record_shapes,
            with_modules=with_modules,
            trace_dir=trace_dir,
        )
        manifest["runtime_device"] = runtime_device_info(torch)
        manifest["report_validation"] = validate_reports(path)
        save_manifest(manifest, status="completed")
        return result
    except BaseException as exc:
        manifest["report_validation"] = validate_reports(path)
        save_manifest(manifest, status="failed", error=exc)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generic Ascend NPU profiler. Define workload() or select an isolated workload with --op-name.",
    )
    parser.add_argument("--name", default="npu_op", help="Trace directory prefix")
    parser.add_argument("--repo", type=Path, default=REPO, help="Source repository recorded in the manifest")
    add_run_arguments(parser)
    parser.add_argument("--op-name", help="Exact isolated operator workload to select; never falls back to workload()")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Parent directory for traces (default: cwd)",
    )
    parser.add_argument(
        "--metrics",
        default="PipeUtilization",
        help="AiCMetrics name or alias: PipeUtilization|MemoryUB|Memory|L2Cache|...",
    )
    parser.add_argument("--level", default="Level1", help="ProfilerLevel: Level0|Level1|Level2")
    parser.add_argument("--wait", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--active", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--skip-first", type=int, default=0)
    parser.add_argument("--steps", type=int, default=None, help="Override loop iterations")
    parser.add_argument(
        "--exec",
        dest="exec_src",
        default=None,
        help="Python source that defines workload(). Runs in an isolated globals dict.",
    )
    parser.add_argument(
        "--exec-file",
        default=None,
        help="Path to a .py file that defines workload().",
    )
    parser.add_argument(
        "--analyze",
        action="store_true",
        help="After profiling, run analyze_profile on the trace",
    )
    parser.add_argument(
        "--kernel-filter",
        default=None,
        help="Substring filter for kernel Name when analyzing",
    )
    args = parser.parse_args(argv)

    if not args.exec_src and not args.exec_file:
        parser.error("Provide --exec or --exec-file that defines workload()")
    if args.exec_src is not None and args.exec_file is not None:
        parser.error("Provide exactly one of --exec or --exec-file")
    if args.device < 0:
        parser.error("device must be >= 0")
    if not args.name or Path(args.name).name != args.name or args.name in {".", ".."}:
        parser.error("name must be a nonempty directory prefix, not a path")

    from npu_workload import initialize_runtime, load_workload

    args.keep_artifacts = retention_choice(args.keep_artifacts)
    source = Path(args.exec_file).read_text(encoding="utf-8") if args.exec_file else args.exec_src
    run_dir = Path(args.out_dir or os.getcwd()).resolve() / f"{args.name}_profiling_{time.time_ns()}"
    run_dir.mkdir(parents=True)
    manifest = new_manifest(
        "fla-ascend-profiling",
        run_dir,
        repo=args.repo,
        source=source,
        keep_artifacts=args.keep_artifacts,
        task_id=args.task_id,
        role=args.role,
        seed=args.seed,
        device=args.device,
        visible_devices=args.visible_devices if args.visible_devices is not None else os.getenv("ASCEND_RT_VISIBLE_DEVICES"),
        op_name=args.op_name,
        exec_file=str(Path(args.exec_file).resolve()) if args.exec_file else None,
    )
    manifest["paths"]["workload_source"] = str(run_dir / "workload_source.py")
    save_manifest(manifest)
    print(f"[profile_npu] run: {run_dir}; metadata: {run_dir / 'metadata.json'}", flush=True)
    try:
        (run_dir / "workload_source.py").write_text(source, encoding="utf-8")
        sys.path.insert(0, str(args.repo.resolve()))
        torch = initialize_runtime(args.seed, args.device, args.visible_devices)
        manifest["runtime_device"] = runtime_device_info(torch)
        save_manifest(manifest)
        workload = load_workload(args.exec_file, args.exec_src, args.op_name)
        if args.op_name:
            print(f"[profile_npu] collecting isolated operator: {args.op_name}")
        trace_dir = profile_callable(
            workload,
            name=args.name,
            out_dir=args.out_dir,
            aic_metrics=args.metrics,
            profiler_level=args.level,
            wait=args.wait,
            warmup=args.warmup,
            active=args.active,
            repeat=args.repeat,
            skip_first=args.skip_first,
            steps=args.steps,
            trace_dir=str(run_dir),
            metadata=manifest,
        )
        if manifest["report_validation"]["status"] != "passed":
            raise RuntimeError(f"No nonempty kernel_details.csv under {run_dir}")
        if args.analyze:
            from analyze_profile import summarize_trace

            summarize_trace(trace_dir, kernel_filter=args.kernel_filter)
    except BaseException as exc:
        manifest["report_validation"] = validate_reports(run_dir)
        save_manifest(manifest, status="failed", error=exc)
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
