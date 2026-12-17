# Ascend profiling reference

Use this reference for collection options, CSV interpretation, and choosing the next optimization. Kernel correctness hazards are in [TRAPS.md](TRAPS.md); implementation examples are in [cases.md](cases.md).

## Collection and analysis

Run the scripts from the active NPU environment. `profile_npu.py` accepts a workload file or inline source. Use `prepare_workload(op_name)` for a selected operator; a standalone `workload()` is also supported without `--op-name`. The profiler executes the selected callable repeatedly, so initialize reusable inputs outside it and make repeated forward/backward calls valid. These commands assume the recorded retention choice is retain; substitute `--no-keep-artifacts` when deletion was requested.

```bash
python .agents/skills/fla-ascend-performance/scripts/profile_npu.py \
  --name l2norm --op-name l2norm --out-dir profile/l2norm-npu \
  --seed 2026 --device 0 --keep-artifacts \
  --metrics PipeUtilization --analyze --exec-file path/to/workload.py
```

For library use, add the scripts directory to `PYTHONPATH` and call `profile_callable`:

```bash
export PYTHONPATH="$PWD/.agents/skills/fla-ascend-performance/scripts${PYTHONPATH:+:$PYTHONPATH}"
```

```python
from profile_npu import profile_callable

trace_dir = profile_callable(fn=workload, name="my_op", out_dir="profile/my_op-npu", aic_metrics="PipeUtilization")
```

The returned directory contains the profiler output:

```text
my_op_profiling_TIMESTAMP/
└── localhost..._ascend_pt/
    └── ASCEND_PROFILER_OUTPUT/
        ├── op_statistic.csv
        └── kernel_details.csv
```

The run also contains `metadata.json`; CLI runs save `workload_source.py`. Pass that exact run directory when analyzing an existing trace. The analyzer takes the first matching CSV under the supplied directory, so a parent containing several runs can select an older result.

```bash
python .agents/skills/fla-ascend-performance/scripts/analyze_profile.py \
  profile/my_op-npu/my_op_profiling_TIMESTAMP --kernel-filter my_kernel --top-k 20
```

`--kernel-filter` applies to kernel details. If no name matches, the analyzer displays the top kernels instead; confirm the printed names before attributing metrics to the target.

## Operator-scoped collection

When an operator is specified, pass its exact name as `--op-name` to `profile_npu.py`. The workload loader selects the isolated callable. Define either `prepare_workload(op_name)`, which prepares just that operator's inputs and returns a zero-argument callable, or a `workloads` dictionary mapping exact names to callables. A specified name never falls back to the default `workload()`. Without `--op-name`, the existing single `workload()` interface remains available.

Prefer lazy preparation for workload files supporting multiple operators:

```python
def prepare_workload(op_name):
    if op_name != "l2norm":
        raise ValueError(f"Unknown operator: {op_name}")
    import torch
    from fla.modules.norm.l2norm import l2norm

    x = torch.randn(1024, 128, device="npu", dtype=torch.bfloat16)

    def selected_workload():
        return l2norm(x)

    return selected_workload
```

Save this example as the workload file used by the collector. For backward collection, prepare `x` with `requires_grad=True` and preallocate `dy` in the factory; inside the callable clear `x.grad`, build a fresh forward graph, and call `y.backward(dy)`. Do not place reference calculations or random generation inside the callable.

Collect with `profile_npu.py --op-name l2norm --exec-file path/to/workload.py` plus the normal profiling options. An operator can comprise several required internal kernels; profile the operator as a unit. Do not infer kernel ownership solely from a substring or exclude required internal stages.

The collector accepts `--seed`, `--device` (logical index), and `--visible-devices`; record these values with the results. Keep workload shapes, dtypes, layouts, optional inputs, and numeric flags fixed as well: equal seeds alone do not reproduce arbitrary Python/NumPy randomness or data-dependent setup. Record these workload-specific settings with the results. Do not override the selected device or seed in the workload.

The collector CLI records run metadata and the task's explicit retention choice. Keep each printed run path, including failed runs, until final validation and reporting. Existing library callers of `profile_callable()` remain noninteractive and must track their own task retention policy unless they supply run metadata.

Use the same explicit `--task-id` across related profiling runs, and label each with `--role baseline`, `--role candidate`, or `--role validation`. Without a task identifier each run defaults to its own directory name. Manifests record the workload SHA-256, git revision/dirty state, best-effort software versions, runtime device information, retention authorization, collection status, report-validation status, and exact artifact paths. Missing environment information remains unavailable; record it manually when required. Workload shapes and options still belong in the workload and final report.

CLI profiling requires a nonempty `kernel_details.csv`. Library profiling records report-validation failure without raising solely for missing reports, preserving its existing collection semantics. Collection completion is not a substitute for reviewing evidence or confirming kernel identity.

The installed `torch_npu` profiler has no operator-name whitelist in `_ExperimentalConfig`; isolation happens through the selected callable and the capture window. Input preparation and reference computation belong outside that callable, and the collector synchronizes before opening the profiler and before advancing steps. Do not run model forwards, unrelated operators, reference comparisons, random input generation, or all-operator loops inside the capture window. The loader selects the callable; it does not sandbox arbitrary workload code or automatically split a model.

Validate captured names against the selected operator and its dependencies. If unrelated work appears, isolate its setup or construct a smaller workload and recollect; filtering exported CSVs does not meet the collection requirement. A missing target or uncertain kernel ownership requires investigation rather than broader capture.

## Choosing metrics

Each profiling run collects one `aic_metrics` set. Use separate runs for complementary metrics and keep the workload unchanged.

| Metric set                                       | Use                                                                     |
| ------------------------------------------------ | ----------------------------------------------------------------------- |
| `PipeUtilization`                                | First pass: compare Cube, Vector, scalar, and memory-transfer activity. |
| `MemoryUB`                                       | Check UB read/write bandwidth when memory traffic may limit the kernel. |
| `Memory`, `MemoryAccess`, `MemoryL0`             | Inspect other memory paths.                                             |
| `L2Cache`                                        | Investigate cache reuse.                                                |
| `ArithmeticUtilization`, `ResourceConflictRatio` | Investigate arithmetic occupancy or resource conflicts.                 |

Available metric names depend on the installed `torch_npu`; the collector reports available names when an option is unknown.

## Diagnosis

Start with total duration in `op_statistic.csv`, then inspect the dominant kernel in `kernel_details.csv`. Correlate these hardware measurements with matching [simulator instructions and timelines](simulator.md) before confirming a bottleneck. Pipe activity alone does not establish the bottleneck. The following entries suggest investigations, not proven causes or permission to optimize. Follow the main skill's workflow to verify each cause separately, optimize only confirmed items, and validate each change with correctness, hardware timing, profiling, and simulation before proceeding to the next item.

| Evidence                                               | Check next                                                                                                   |
| ------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------ |
| Target kernel absent or many small fallback operations | Backend selection and fusion.                                                                                |
| High Vector or Cube activity                           | Tile shape, useful work per tile, and scalar overhead around compute.                                        |
| High MTE activity                                      | Reuse, intermediate writebacks, and strided loads; inspect [gate loading](g-contiguous-loading.md).          |
| High scalar activity                                   | Address generation, branches, and repeated per-tile setup.                                                   |
| High UB bandwidth with low compute activity            | Live buffers, layout conversions, and repeated UB reads/writes.                                              |
| Low activity despite UB overflow at larger tiles       | Mutually exclusive DMA paths may remain live; see [DMA splitting](TRAPS.md#dma-paths-and-optional-pointers). |
| Many host launches for grid chunks                     | Consider a 1D task loop with the appropriate Cube or Vector core count.                                      |

## UB planning

Estimate peak live storage from simultaneous buffers, their dtype, and any compiler-created copies. Use `fla.utils.ascend_ub_manager` for device capacity and tiling rather than hard-coding the UB size. The helper's safety margin reserves capacity; it is separate from the multiplier that estimates live buffers.

If more capacity is available, test a larger tile and verify compilation and numerics. If the live set already fills the budget, improve reuse or split stages. Model forward and backward separately; inline gate computation can need more UB than a precomputed-gate path.

Useful code locations:

- `fla/utils/ascend_ub_manager.py`: tiling and grid helpers.
- `fla/utils/hardware.py`: `get_multiprocessor_count`, including `use_aicore=True` for Cube work.
- `fla/modules/norm/triton_ascend/l2norm.py`: entry-point registration and the Ascend implementation.
- `tests/ops/test_gdn.py`, `tests/ops/test_solve_tril.py`, and `tests/modules/test_conv.py`: relevant kernel comparisons.
