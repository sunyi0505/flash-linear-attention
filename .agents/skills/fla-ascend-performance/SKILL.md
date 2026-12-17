---
name: fla-ascend-performance
description: Profile and optimize FLA Triton-Ascend kernels using NPU traces, with guidance for UB capacity, memory movement, launch limits, and numerical correctness.
---

# Ascend kernel performance

Use this skill for operator performance work in `triton_ascend.py` and `triton_ascend/` backend implementations. Follow [fla-optimization-loop](../fla-optimization-loop/SKILL.md) for sustained optimization and [CONTRIBUTING](../../../CONTRIBUTING.md#benchmarking) for validation and reporting.

Keep collection, analysis, and benchmarks in the active Python/NPU environment. If it is not configured, activate the project's Ascend environment first.

## 1. Establish the baseline

At the start of an optimization task, ask once whether to retain intermediate artifacts after optimization, unless the user has already specified the choice for this task. Use a structured question with retain and delete-after-optimization choices, record the answer as the task's retention policy, and reuse it for all baseline collections, experiments, retries, and intermediate validation. Do not ask again within the same task unless the user changes the policy. Ask again when starting a separate optimization task.

Locate the public entry, dispatch route, and Ascend kernel. Record the supported inputs and production workloads, baseline commit, and synchronized latency. Preserve the public API, validated algorithm, reference, and tolerances. Confirm the intended NPU kernel runs; a Torch fallback must not hide an unsupported path or kernel bug.

## 2. Collect a trace

Apply the task's recorded retention policy without prompting during collection or intermediate validation. Preview-only commands do not collect artifacts. For every collector CLI invocation, pass the saved policy explicitly as `--keep-artifacts` or `--no-keep-artifacts` so repeated and background processes do not prompt or wait for terminal input.

Track the exact artifact directories for every run, including failed and rejected experiments, and record the task's retention policy in run metadata. Keep generated files in task-owned locations. A delete-after-optimization choice still requires collecting debug artifacts and snapshots and retaining them through all analysis and validation; it does not disable collection or permit premature deletion.

When the user specifies an operator, scope profiling to that operator before collecting. Pass the same exact `--op-name` to the collector and provide an isolated workload through `prepare_workload(op_name)` or `workloads[op_name]`. A missing target must fail; never fall back to an all-operator workload, model forward, or benchmark sweep. Prepare only the selected operator's inputs outside collection, preallocate gradients and references, and drain setup work before profiling. The measured callable contains only that operator and its requested backward path; its required internal kernels remain in scope. See [operator selection](references/reference.md#operator-scoped-collection).

Use the existing collector instead of duplicating profiler setup. Run from the repository root; use the isolated factory in [the workload example](references/reference.md#operator-scoped-collection). The following example assumes the task's recorded choice is retain; use `--no-keep-artifacts` instead if deletion was requested. Record the seed, logical device, visibility, and workload settings for reproducible profiling.

```bash
python .agents/skills/fla-ascend-performance/scripts/profile_npu.py \
  --name l2norm --op-name l2norm --out-dir profile/l2norm-npu \
  --seed 2026 --device 0 --keep-artifacts \
  --metrics PipeUtilization --analyze \
  --kernel-filter l2norm --exec-file path/to/workload.py
```

One run collects one `aic_metrics` set. Start with `PipeUtilization`; collect `MemoryUB` separately when UB bandwidth is relevant. The default schedule is one warmup step and one active step. Warm the workload enough to exclude compilation from the measurement.

The collector prints the exact trace directory. To revisit it, pass that directory to [the analyzer](scripts/analyze_profile.py); see [collection and metrics](references/reference.md#collection-and-analysis) for the library interface and output layout.

## 3. Diagnose bottlenecks

Use `op_statistic.csv` to find the dominant operation, then `kernel_details.csv` to inspect its duration and pipe activity. Confirm the dispatch route before tuning a small or missing target kernel. Distinguish compilation failure, UB overflow, grid limits, numerical errors, and measured performance limits; they need different fixes.

Use the [diagnosis table](references/reference.md#diagnosis) to choose the next experiment. Change one relevant factor, then measure whether the expected duration and pipe metrics moved.

## 4. Optimize within the kernel contract

- Estimate the peak live UB footprint and use `fla.utils.ascend_ub_manager` for device capacity and tiling. Model forward and backward separately; fuse only when the live set fits.
- Match the launch to the work: Cube kernels use Cube cores, Vector kernels use Vector cores. Handle the grid limit through the existing helpers or a 1D task loop.
- Preserve numerical precision, optional inputs, and fixed/variable-length behavior. Verify tail handling and pointer arithmetic before increasing tiles or fusing stages.
- Omit `num_warps` and `num_stages` from Ascend launches and autotune settings; these are unsupported on this backend.
- Check [compiler and memory traps](references/TRAPS.md) when changing DMA paths, pointer arithmetic, or launch indexing. Use [contiguous gate loading](references/g-contiguous-loading.md) when gate loads along time are strided.
- Use [SIMD/SIMT hybrid optimization](references/simd-simt-optimization.md) when investigating random GM reads from small inputs or long SIMD compare/mask/select sequences. Verify target hardware and compiler support before applying Ascend C examples to Triton.

[Kernel cases](references/cases.md) explain existing convolution, recurrence, and solve implementations. Their tile choices are workload-specific examples.

## 5. Validate and measure

Run kernel comparisons and the affected operator/layer tests, including supported gradients, variable lengths, optional inputs, and boundary shapes. Keep NaN poisoning enabled and confirm that dispatch exercises the changed path. Run the full relevant correctness gate before reporting a speedup; a `--gate-k` subset is an iteration check.

Compare synchronized forward and forward/backward latency on the same NPU, then repeat the relevant profiler collection. Report the timing change, the metrics that explain it, any compiler limitation encountered, and untested cases. If the expected metrics do not change, revisit the diagnosis before adding another optimization.

## 7. Finalize and clean intermediate artifacts

After optimization finishes, including an unsuccessful or explicitly stopped optimization, finish the final findings and validation record before cleanup. For every run whose answer was delete-after-optimization, delete all task-generated intermediate artifacts: profiling traces, simulator captures, compiler dumps and task-local caches, source snapshots, copied workloads, logs, and temporary analysis/experiment files. Include baseline, candidate, failed, and rejected runs. Preserve final code and the final report; state that raw evidence was deleted by request.

Use [the run cleanup tool](scripts/cleanup_simulation.py) with exact recorded profiling/simulation run paths and `--optimization-finished`; it removes only runs explicitly marked for cleanup. Remove separately recorded temporary analysis artifacts within their own task-owned paths. Never delete shared parents, pre-existing data, original workload files, the user's sources, or a shared compiler cache. Retain runs marked for retention. Report cleanup completion and any paths that could not be deleted; do not silently leave pending cleanup at the end of the task.
