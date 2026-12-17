# Single-kernel simulation and analysis

Analyze an existing exact `OPPROF_*` capture and its retained Python source snapshot. The source analyzer runs without FLA imports or a collector; missing snapshots leave historical source text unavailable.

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

Run the affected correctness gate and synchronized real-device forward/forward-backward benchmarks using the main skill workflow. Accept the item only when correctness passes, hardware improvement is reproducible, and both evidence sources explain the change. If it fails or remains inconclusive, discard your experimental change or continue investigating that item before adding another optimization. After acceptance, refresh only the `diagnostic_baseline` and reassess the remaining bottlenecks; retain the immutable `original_baseline` for a direct final comparison in one measurement session.

Simulator time explains a mechanism; it is not an end-to-end latency or speedup measurement. Report measured hardware timing separately from simulator evidence, record each item's outcome, and identify any untested shapes or paths.
