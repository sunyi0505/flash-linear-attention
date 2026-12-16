# Single-kernel simulation and analysis

Use `msopprof simulator` together with real-device profiling to establish the cause of each candidate kernel bottleneck. Profiling establishes hardware cost and activity; simulation supplies instruction, synchronization, and critical-path evidence. Neither source inspection nor one report alone establishes the cause. If matching simulation is unavailable, document the gap and leave the diagnosis unverified instead of proceeding with speculative optimization. The bundled `scripts/simulate_npu.py` accepts any Ascend operator workload through `--exec-file` or `--exec`, calls `workload()` once, and captures selected matching kernel launches. It has no operator-specific imports, shape assumptions, or dtype restrictions; actual execution support depends on the operator, backend, and installed simulator.

## 1. Match the real workload

Record the source commit and local diff, Python/CANN/torch_npu/Triton versions, hardware, backend flags, dtype, shape, layout, optional inputs, and forward/backward mode. Include operator-specific settings such as chunk size or Q/K normalization when relevant. Take the kernel name from `kernel_details.csv` collected on the same workload. A name from another backend or a kernel disabled by the selected options will not produce useful data.

Use the same workload file with `profile_npu.py` and `simulate_npu.py`. It must initialize inputs and define a zero-argument `workload()` callable. Put the selected operator invocation inside that callable; the launcher executes it once without warmup. Keep top-level setup free of target-kernel calls because msopprof also observes initialization. Select shapes, dtypes, states, variable-length inputs, gradients, and forward/backward behavior in the workload itself; the launcher does not infer the operator's API or backward contract. Make the callable repeatable for the real-device profiler, including clearing gradients or rebuilding an autograd graph as needed.

If the user specifies an operator, use the same exact `--op-name` in both collectors and define an isolated `prepare_workload(op_name)` factory or `workloads[op_name]` entry as described in [operator-scoped collection](reference.md#operator-scoped-collection). The selected name must exist; there is no fallback to a default or all-operator callable. Prepare only that operator's inputs and run only its requested path. Also pass `--kernel-name` for a concrete kernel belonging to the selected operator; this is msopprof's capture filter, whereas the profiler's `--kernel-filter` only filters analysis output. Capture each relevant internal kernel separately without including unrelated operators or broadening to a model workload.

For example, a workload file for L2 normalization can contain:

```python
import torch
from fla.modules.norm.l2norm import l2norm

x = torch.randn(1024, 128, device="npu", dtype=torch.bfloat16, requires_grad=True)
dy = torch.randn_like(x)

def workload():
    x.grad = None
    y = l2norm(x)
    y.backward(dy)
```

For forward-only collection, omit `backward` and gradient setup. For GDN, KDA, convolution, or any other operator, replace the imports, inputs, and callable body without modifying the launcher. File workloads receive `__file__` and can import helper modules from their own directory; relative data paths should be resolved against `__file__`. Inline source has no `__file__`. The repository is placed first on the worker's import path. The worker selects `--device` and seeds Torch before loading the workload; explicit devices or seeds in the workload must agree with the baseline.

Activate the Ascend Python environment and source the installed CANN `set_env.sh`. Check `msopprof simulator --help` for the supported SoC, core-selection syntax, and metric sets. Pass the actual simulator SoC identifier explicitly; `Ascend950DT_9582` below is an example from the source workflow, not a portable hardware default.

## 2. Preview and collect

Run from the repository root:

```bash
python .agents/skills/fla-ascend-performance/scripts/simulate_npu.py \
  --current-env --soc-version Ascend950DT_9582 \
  --kernel-name l2norm_fwd_kernel \
  --exec-file path/to/workload.py \
  --out-dir profile/npu_simulations --dry-run
```

Check the printed Python path, source repository, device visibility, cache directory, and command, then rerun without `--dry-run`. Preview does not import Torch, invoke the simulator, or create output. To source CANN in the launcher instead, omit `--current-env` and supply `--python /path/to/env/bin/python --cann-env /path/to/set_env.sh`.

Ask whether to retain intermediate artifacts once when starting an optimization task, unless the user has already specified the policy for that task. Reuse the recorded answer throughout baseline collection, optimization experiments, retries, and intermediate validation; do not ask on every collection. Pass the task's policy explicitly to every launcher invocation with `--keep-artifacts` or `--no-keep-artifacts`. Without a flag, the standalone launcher prompts interactively with no default; EOF without an answer stops collection. Agent/background invocations must always supply the saved choice to avoid repeated prompts. `--dry-run` does not prompt or create files. The task's choice is copied into each run's `metadata.json`. A separate optimization task starts with a new retention decision.

`--no-keep-artifacts` defers cleanup until optimization ends, not until the collector exits. All captures, source snapshots, dumps, and logs remain available for analysis, comparisons, and validation in the meantime. Track each run's exact path under the task's retention policy, including failed experiments. Apply a changed policy if the user explicitly requests one; intermediate validation itself does not require another question.

The launcher enforces `TRITON_DISABLE_LINE_INFO=0` and `TRITON_DEBUG=1`, enables intermediate retention with `TRITON_KERNEL_DUMP=1`, and directs compiler debug artifacts to the task's `triton-dump/` through `TRITON_DUMP_DIR`. It sets `TRITON_ALWAYS_COMPILE=1` so a warm cache cannot bypass compilation and leave the task without dumps. `USE_IR_LOC` is removed rather than inherited because it can replace Python locations with IR coordinates. These settings are reapplied after sourcing CANN and recorded in `metadata.json`.

`TRITON_CACHE_DIR` is also forced to the task's `triton-cache/`, isolating generated compiler caches for later cleanup without deleting an inherited shared cache.

Line information alone does not guarantee Python locations: some Triton-Ascend versions emit original locations during bytecode-to-text conversion only in debug mode. Validate the generated artifacts and source reports. Debug can also affect device assertions and other debugging behavior; it is not guaranteed to be performance-neutral. Compare simulator captures under the same debug settings and measure production hardware latency separately without those forced debug settings. Simulator cycles are not non-debug board execution time.

To capture a backward kernel, use a workload that executes backward and select its name from the real trace. The same invocation also accepts inline source instead of a file:

```bash
python .agents/skills/fla-ascend-performance/scripts/simulate_npu.py \
  --current-env --soc-version Ascend950DT_9582 \
  --kernel-name l2norm_bwd_kernel --launch-count 1 --metrics PipeUtilization \
  --exec 'import torch
from fla.modules.norm.l2norm import l2norm
x = torch.randn(1024, 128, device="npu", dtype=torch.bfloat16, requires_grad=True)
dy = torch.randn_like(x)
def workload():
    x.grad = None
    l2norm(x).backward(dy)'
```

Use `--visible-devices` to set `ASCEND_RT_VISIBLE_DEVICES`; otherwise it is inherited. `--device` selects the logical index after filtering, so a single visible physical device normally uses `--device 0`.

Start with `--launch-count 1` and `PipeUtilization`. Launch count limits matching captures, not workload calls; an operator can launch the same kernel several times, and setup or JIT/autotuning may add launches. Confirm the captured specialization corresponds to the measured kernel before increasing the count. Do not put the worker or workload body in a benchmark or profiler warmup loop: each matching launch can trigger another expensive simulation.

The script accepts comma-separated simulator metrics including `PipeUtilization`, optionally with `ResourceConflictRatio`, `PMSampling`, or `Overhead`; it requires `PipeUtilization` and rejects `PMSampling`/`Overhead` for Ascend950. The installed tool may impose further constraints. Real-device sets such as `MemoryUB` are not interchangeable with simulator options.

Use `--core-id` when a representative core is sufficient and verify the tool's selection syntax first. A single core may miss tail work or inter-core imbalance. Use `--dump` only when instruction-level evidence is needed; dumps can be large. `--timeout` is in minutes (default 30), not seconds.

## 3. Validate the capture

The launcher prints a unique `run_TIMESTAMP` directory containing `metadata.json`, `workload_source.py`, `python-sources.json`, `triton-dump/`, task-local `triton-cache/`, `simulator.log`, and the tool's `OPPROF_*` output. Before launching collection it snapshots project Python sources and the supplied workload. Each saved entry contains its original filename, text, and SHA-256. File workloads execute at their original path to preserve helper imports and resource paths; keep sources unchanged during capture.

Snapshot defaults are at most 5,000 files, 2 MiB of source bytes per file, and 64 MiB of total source bytes. Adjust these with `--snapshot-max-files`, `--snapshot-max-file-bytes`, and `--snapshot-max-total-bytes`. Symlinks, generated/environment directories, and the output directory are excluded; unreadable, oversized, or non-UTF-8 files are skipped and counted. Limits apply to source contents; the JSON includes additional metadata and escaping overhead. Check `skipped` and `file_limit_reached` before assuming complete coverage. External imported dependencies are not automatically snapshotted.

Historical source display must use only `python-sources.json`; never read the current checkout or workload as a fallback. A missing snapshot, excluded file, out-of-range line, or unmapped location must remain explicitly unavailable. Keep the exact run and capture paths with the source revision; do not analyze a parent containing unrelated experiments.

Check all of the following before interpreting performance:

- The worker reaches `Workload finished.` and the simulator completes collection and parsing.
- The log identifies the expected SoC and target kernel, with no initialization, child-process, timeout, or parsing failure.
- The selected `OPPROF_*` capture contains nonempty reports for the expected core types and matching launch.
- Compiler artifacts are present in `triton-dump/`, and source reports preserve Python locations that can be matched to the snapshot. Record missing or IR-only attribution as a gap rather than inventing line-level costs.

Some msopprof versions return zero despite a failed child or empty capture. The launcher detects common error strings, but a zero exit code alone is insufficient. If reports are missing, first check the kernel name, workload callable, forward/backward behavior, dispatch route, shape, and optional inputs; then check the environment and SoC support. Do not increase the timeout for a kernel that never launches.

## 4. Read the reports

Output names depend on the installed msopprof version. In the source workflow, each `OPPROF_*` directory contained `simulator/trace.json`, per-core traces, and files such as:

- `simulator/core0.cubecore0/core0.cubecore0_instr_exe.csv`
- `simulator/core0.veccore0/core0.veccore0_instr_exe.csv`
- `simulator/core0.veccore1/core0.veccore1_code_exe.csv`

Instruction CSV columns include `instr`, `addr`, `pipe`, `call_count`, `cycles`, `running_time(us)`, and `detail`. Source CSV columns include `code`, `call_count`, `cycles`, and `running_time(us)`. Inspect headers before parsing; some versions emit JSON-like `detail` fields that are not cleanly escaped CSV or valid JSON. The scalar columns are sufficient for an initial ranking.

To inspect the top rows of one exact report without importing FLA:

```bash
python - /path/to/OPPROF_capture/simulator/core0.veccore0/core0.veccore0_instr_exe.csv <<'PY'
import csv
import sys

with open(sys.argv[1], newline="") as source:
    rows = list(csv.DictReader(source))
rows.sort(key=lambda row: float(row["cycles"]), reverse=True)
for row in rows[:20]:
    print({key: row[key] for key in row if key != "detail"})
PY
```

### Required source-line cycle accounting

For every capture, run the generic source analyzer on one exact `OPPROF_*` directory:

```bash
python .agents/skills/fla-ascend-performance/scripts/analyze_simulator.py \
  /path/to/run_TIMESTAMP/OPPROF_capture
```

The default CSV output includes every reported source location, sorted by total cycles within each core type. Use `--json` for full report provenance and structured rows; `--sources /path/to/python-sources.json` selects an explicitly retained snapshot. Otherwise the analyzer looks for the snapshot in the capture's task directory. It never reads live Python sources.

For each Python line, sum the report's `cycles` across its rows and selected cores of the same type. Record `total_cycles`, its share of attributed cycles for that core type (`cycles_pct`), summed `call_count`, `cycles_per_call`, `max_core_cycles`, participating `core_count`, and `per_core_cycles`. Cube and Vector totals remain separate; these are attributed-work totals, not elapsed cycles. The analyzer includes snapshot source text and `source_status`, retaining unmapped entries such as `internal:0` in the denominator so missing attribution is visible. A Python line absent from the report has no reported cycle attribution; do not assign it zero cost or infer a one-to-one correspondence between Python statements and machine instructions.

Use line totals and shares to prioritize candidate hotspots. Inspect cycles per call and counts to distinguish repeated work from expensive executions, then compare per-core distributions and the timeline to establish whether that line delays the kernel. Identify the source operation and its generated instructions from the retained debug artifacts. A high total alone does not establish critical-path cost: the line may include overlapping instructions or waits caused by another producer.

Follow this analysis order:

1. Produce the complete source-line cycle totals and rank hotspots within each core type. Display Python text only from the snapshot and keep unavailable attribution explicit.
2. Inspect the merged and per-core `trace.json` in a compatible timeline viewer. Establish the capture duration, active cores, Cube/Vector overlap, transfer overlap, idle gaps, and the last core to finish. Inspect both Vector subcores when present.
3. Map high-cycle lines to generated instructions and rank instruction rows, keeping the pipe, call count, and instruction address. Separate compute, transfers, scalar/control work, and synchronization. An `internal:0` or IR-only location needs instruction/dump evidence before attribution to a Python line.
4. Trace long waits to the producing pipe and surrounding work. `WAIT_INTRA_BLOCKI` or `SET_INTRA_BLOCKI` near the top does not by itself prove synchronization is removable: the delay may originate in Cube computation, data transfer, or another subcore.
5. Compare representative and tail cores. Idle Cube time with busy Vector work suggests inspecting vector-side preparation or epilogues; idle Vector time around Cube work suggests checking the dependency chain. Repeated memory instructions suggest inspecting layout, reuse, alignment, or generated DMA paths. Confirm these hypotheses in the timeline and source.

Instruction and source-row times can overlap and may include waits or version-specific excluded durations. Do not sum them into kernel wall time, sum core durations, or add pipe utilization percentages. Use the timeline for the critical path. `analyze_profile.py` reads real-device `op_statistic.csv` and `kernel_details.csv`; it does not parse these simulator instruction/source CSVs.

## 5. Verify each cause before optimization

Follow the evidence and acceptance gates in the main skill. Keep an ordered record for each candidate bottleneck:

- Observation: real-device kernel duration, contribution to operator time, pipe metrics, and exact profiling artifacts.
- Mechanism: matching simulator capture, snapshotted source line, total cycles and share, cycles per call, per-core distribution, instruction, dependency, and critical-path interval.
- Verification: proposed cause, competing explanations, one controlled experiment, predicted changes, and observed profiling/simulator results.
- Decision: unverified, confirmed, or rejected, with the evidence supporting that status.

Verify these items one at a time. Additional collection or a minimal diagnostic change can test a hypothesis, but do not treat the experimental change as an accepted optimization. A wait count, busy pipe, expensive source row, or isolated timing improvement is insufficient by itself. Resolve disagreement between profiling and simulation before confirming the cause; check capture matching, specialization, core selection, and simulator limitations first.

## 6. Optimize and validate one confirmed item

Only after confirming an item's cause, make one targeted optimization. Repeat the same workload, SoC, capture selection, metrics, and debug/dump settings, keeping baseline and candidate captures and snapshots separate. Recollect real-device profiling as well as simulation and explain whether hardware metrics, per-line total cycles and shares, instruction counts, waits, overlap, and the critical path changed as predicted. Match equivalent source operations using each capture's snapshot and dumps when edits move line numbers.

Run the affected correctness gate and synchronized real-device forward/forward-backward benchmarks using the main skill workflow. Accept the item only when correctness passes, hardware improvement is reproducible, and both evidence sources explain the change. If it fails or remains inconclusive, discard your experimental change or continue investigating that item before adding another optimization. After acceptance, refresh the baseline and reassess the remaining bottlenecks.

Simulator time explains a mechanism; it is not an end-to-end latency or speedup measurement. Report measured hardware timing separately from simulator evidence, record each item's outcome, and identify any untested shapes or paths.

## 7. Apply the recorded retention choices

When optimization has ended and the final findings are recorded, delete each run marked `keep_artifacts: false` using its exact path:

```bash
python .agents/skills/fla-ascend-performance/scripts/cleanup_simulation.py \
  /path/to/run_TIMESTAMP --optimization-finished
```

The cleanup tool checks task identity and explicit cleanup authorization before deleting the entire run directory, including captures, snapshots, compiler dumps/cache, copied workload, metadata, and logs. It refuses retained runs and shared parent directories. Do not invoke it while analysis or validation still needs those files. Also remove separately tracked profiling outputs and temporary analysis/experiment files marked for deletion, including those from failed or rejected runs. Preserve final code and findings, original sources/workloads, pre-existing data, and runs marked for retention. Report any incomplete cleanup and make clear that deleted raw evidence is no longer available.
