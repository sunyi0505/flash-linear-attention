---
name: fla-ascend-performance
description: Profile and optimize FLA Triton-Ascend kernels using NPU traces and msopprof single-kernel simulation, with guidance for instruction and timeline analysis, UB capacity, memory movement, launch limits, and numerical correctness.
---

# Ascend kernel performance

Use this skill for operator performance work in `triton_ascend.py` and `triton_ascend/` backend implementations. Follow [fla-optimization-loop](../fla-optimization-loop/SKILL.md) for sustained optimization and [CONTRIBUTING](../../../CONTRIBUTING.md#benchmarking) for validation and reporting.

Keep collection, analysis, and benchmarks in the active Python/NPU environment. If it is not configured, activate the project's Ascend environment first.

Performance diagnosis must combine real-device profiling and matching simulator results. Source inspection, intuition, and prior cases can suggest hypotheses but cannot establish a bottleneck. If either evidence source is missing or the results disagree, record the gap and collect or reconcile evidence before optimizing that item.

## 1. Establish the baseline

At the start of an optimization task, ask once whether to retain intermediate artifacts after optimization, unless the user has already specified the choice for this task. Use a structured question with retain and delete-after-optimization choices, record the answer as the task's retention policy, and reuse it for all baseline collections, experiments, retries, and intermediate validation. Do not ask again within the same task unless the user changes the policy. Ask again when starting a separate optimization task.

Locate the public entry, dispatch route, and Ascend kernel. Record the supported inputs and production workloads, baseline commit, and synchronized latency. Preserve the public API, validated algorithm, reference, and tolerances. Confirm the intended NPU kernel runs; a Torch fallback must not hide an unsupported path or kernel bug.

## 2. Collect a trace

Apply the task's recorded retention policy without prompting during collection or intermediate validation. Preview-only commands do not collect artifacts. For every simulator invocation, pass the saved policy explicitly as `--keep-artifacts` or `--no-keep-artifacts` so repeated and background processes do not prompt or wait for terminal input.

Track the exact artifact directories for every run, including failed and rejected experiments, and record the task's retention policy in run metadata. Keep generated files in task-owned locations. A delete-after-optimization choice still requires collecting debug artifacts and snapshots and retaining them through all analysis and validation; it does not disable collection or permit premature deletion.

When the user specifies an operator, scope both profiling and simulation to that operator before collecting. Pass the same exact `--op-name` to both scripts and provide an isolated workload through `prepare_workload(op_name)` or `workloads[op_name]`. A missing target must fail; never fall back to an all-operator workload, model forward, or benchmark sweep. Prepare only the selected operator's inputs outside collection, preallocate gradients and references, and drain setup work before profiling. The measured callable contains only that operator and its requested backward path; its required internal kernels remain in scope. See [operator selection](references/reference.md#operator-scoped-collection).

For simulation, also select a concrete `--kernel-name` belonging to that operator from its isolated real-device trace. Collect its kernels separately as needed; do not widen the kernel selector to include unrelated names. An analysis-only `--kernel-filter` is not a collection filter. Inspect captured names for contamination and fix the workload and recollect if unrelated operators appear; do not hide broad collection with post-processing.

Use the existing collector instead of duplicating profiler setup. Run from the repository root; the workload file initializes its inputs and defines a repeatable `workload()` callable.

```bash
python .agents/skills/fla-ascend-performance/scripts/profile_npu.py \
  --name my_op --out-dir profile/my_op-npu \
  --metrics PipeUtilization --analyze \
  --kernel-filter my_kernel --exec-file path/to/workload.py
```

One run collects one `aic_metrics` set. Start with `PipeUtilization`; collect `MemoryUB` separately when UB bandwidth is relevant. The default schedule is one warmup step and one active step. Warm the workload enough to exclude compilation from the measurement.

The collector prints the exact trace directory. To revisit it, pass that directory to [the analyzer](scripts/analyze_profile.py); see [collection and metrics](references/reference.md#collection-and-analysis) for the library interface and output layout.

## 3. Diagnose bottlenecks

Use `op_statistic.csv` to find the dominant operation, then `kernel_details.csv` to inspect its duration and pipe activity. Confirm the dispatch route before tuning a small or missing target kernel. Distinguish compilation failure, UB overflow, grid limits, numerical errors, and measured performance limits; they need different fixes.

Use the [diagnosis table](references/reference.md#diagnosis) to choose what to investigate, not to declare a root cause. For each candidate bottleneck, correlate measured hardware duration and pipe activity with simulator instructions, source locations, dependencies, and critical-path intervals from the same revision, workload, and kernel specialization.

Follow [single-kernel simulation and analysis](references/simulator.md) for each target kernel under investigation. Use [the generic simulator launcher](scripts/simulate_npu.py) with the same `--exec-file` workload used for profiling, or inline `--exec` source defining `workload()`. The launcher calls it once; operator imports, shapes, dtypes, optional inputs, and forward/backward behavior belong in the workload. Select the kernel name from that workload's real-device trace. Preview with `--dry-run`, then capture one matching launch with `PipeUtilization` and an explicit `--soc-version`.

Validate the captured kernel and nonempty reports before ranking per-core instruction/source CSVs and inspecting the timeline. Trace waits to their producers and compare Cube/Vector subcores; overlapping instruction times must not be summed into kernel latency.

Run [the simulator source analyzer](scripts/analyze_simulator.py) for each capture to account for every reported Python line's total cycles, share of attributed cycles, call count, cycles per call, and per-core distribution. Rank these line totals to identify candidate hotspots, then establish their critical-path impact using instructions, waits, timelines, and real-device profiling. Keep Cube/Vector accounting separate and retain unmapped attribution; do not invent zero costs for unreported lines.

The launcher enforces `TRITON_DISABLE_LINE_INFO=0`, `TRITON_DEBUG=1`, intermediate retention, recompilation, and task-local `triton-dump/`, and removes `USE_IR_LOC`. Line information alone may not preserve Python locations without debug mode. Debug can affect device assertions and execution behavior; simulator cycles are not non-debug board timing. Before collection, save bounded project source snapshots to `python-sources.json`. Display historical Python text only from that snapshot, with no fallback to current files; see the simulation reference for limits and missing-source handling.

## 4. Verify bottlenecks one at a time

Maintain an ordered list of candidate bottlenecks. For each item, record the observed symptom, exact profiling and simulator artifact paths, relevant measurements, proposed cause, competing explanations, and a controlled experiment with predicted metric changes. Mark its status as unverified, confirmed, or rejected.

Validate each item separately with a targeted measurement or a minimal diagnostic change, changing one factor at a time. A diagnostic change is an experiment, not an accepted optimization. Confirm the cause only when profiling and simulator evidence support the same mechanism and the experiment produces the predicted changes; a latency fluctuation alone is insufficient. If evidence is missing, contradictory, or inconclusive, keep the item unverified and investigate further. Do not optimize it based on speculation.

## 5. Optimize confirmed bottlenecks

Optimize only confirmed items, one at a time, within the kernel contract. State the evidence supporting the chosen change and its expected effect before editing. Complete the validation in step 6 and retain or discard that candidate before moving to the next item; do not stack unvalidated changes.

- Estimate the peak live UB footprint and use `fla.utils.ascend_ub_manager` for device capacity and tiling. Model forward and backward separately; fuse only when the live set fits.
- Match the launch to the work: Cube kernels use Cube cores, Vector kernels use Vector cores. Handle the grid limit through the existing helpers or a 1D task loop.
- Preserve numerical precision, optional inputs, and fixed/variable-length behavior. Verify tail handling and pointer arithmetic before increasing tiles or fusing stages.
- Omit `num_warps` and `num_stages` from Ascend launches and autotune settings; these are unsupported on this backend.
- Check [compiler and memory traps](references/TRAPS.md) when changing DMA paths, pointer arithmetic, or launch indexing. Use [contiguous gate loading](references/g-contiguous-loading.md) when gate loads along time are strided.
- Use [SIMD/SIMT hybrid optimization](references/simd-simt-optimization.md) when investigating random GM reads from small inputs or long SIMD compare/mask/select sequences. Verify target hardware and compiler support before applying Ascend C examples to Triton.

[Kernel cases](references/cases.md) explain existing convolution, recurrence, and solve implementations. Their tile choices are workload-specific examples.

## 6. Validate each optimization and measure

Run kernel comparisons and the affected operator/layer tests, including supported gradients, variable lengths, optional inputs, and boundary shapes. Keep NaN poisoning enabled and confirm that dispatch exercises the changed path. Run the full relevant correctness gate before reporting a speedup; a `--gate-k` subset is an iteration check.

For every candidate, compare synchronized forward and forward/backward latency on the same NPU, then repeat both profiling and simulation with matching settings. Check whether the predicted hardware metrics, instructions, waits, overlap, and critical path changed, and whether relevant workloads regressed. Accept a change only with passing correctness, reproducible hardware improvement, and evidence explaining the effect. Discard your unsuccessful experimental change without disturbing unrelated work, or continue investigating it before proceeding.

Report each item's evidence, experiment, correctness result, before/after timing and metrics, and accepted/rejected/unresolved outcome. If the expected metrics do not change, revisit the diagnosis before adding another optimization. After accepting a change, refresh the baseline and reassess remaining items because the limiting bottleneck may have moved. Report compiler limitations and untested cases explicitly.

## 7. Finalize and clean intermediate artifacts

After optimization finishes, including an unsuccessful or explicitly stopped optimization, finish the final findings and validation record before cleanup. For every run whose answer was delete-after-optimization, delete all task-generated intermediate artifacts: profiling traces, simulator captures, compiler dumps and task-local caches, source snapshots, copied workloads, logs, and temporary analysis/experiment files. Include baseline, candidate, failed, and rejected runs. Preserve final code and the final report; state that raw evidence was deleted by request.

Use [the simulation cleanup tool](scripts/cleanup_simulation.py) with exact recorded run paths and `--optimization-finished`; it removes only runs explicitly marked for cleanup. Remove separately recorded profiling and temporary analysis artifacts within their own task-owned paths. Never delete shared parents, pre-existing data, original workload files, the user's sources, or a shared compiler cache. Retain runs marked for retention. Report cleanup completion and any paths that could not be deleted; do not silently leave pending cleanup at the end of the task.
