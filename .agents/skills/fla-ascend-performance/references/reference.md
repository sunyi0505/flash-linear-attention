# Ascend profiling reference

Use this reference for collection options, CSV interpretation, and choosing the next optimization. Kernel correctness hazards are in [TRAPS.md](TRAPS.md); implementation examples are in [cases.md](cases.md).

## Collection and analysis

Run the scripts from the active NPU environment. `profile_npu.py` accepts a workload file or inline source defining `workload()`. It executes that callable repeatedly, so initialize reusable inputs outside the callable and make repeated forward/backward calls valid.

```bash
python .agents/skills/fla-ascend-performance/scripts/profile_npu.py \
  --name my_op --out-dir profile/my_op-npu \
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

Pass that exact run directory when analyzing an existing trace. The analyzer takes the first matching CSV under the supplied directory, so a parent containing several runs can select an older result.

```bash
python .agents/skills/fla-ascend-performance/scripts/analyze_profile.py \
  profile/my_op-npu/my_op_profiling_TIMESTAMP --kernel-filter my_kernel --top-k 20
```

`--kernel-filter` applies only to displayed kernel details, not collection. If no name matches, the analyzer reports the mismatch without displaying unrelated kernel details. The operation summary still describes the collected workload.

## Operator-scoped collection

When an operator is specified, pass its exact name as `--op-name` to both `profile_npu.py` and `simulate_npu.py`. They use the same workload loader. Define either `prepare_workload(op_name)`, which prepares just that operator's inputs and returns a zero-argument callable, or a `workloads` dictionary mapping exact names to callables. A specified name never falls back to the default `workload()`. Without `--op-name`, the existing single `workload()` interface remains available.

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

Collect with `profile_npu.py --op-name l2norm --exec-file path/to/workload.py` plus the normal profiling options. Use the identical selector and source for simulation, adding a concrete `--kernel-name` from that isolated trace. An operator can comprise several required internal kernels; profile the operator as a unit and simulate its target kernels separately. Do not infer kernel ownership solely from a substring or exclude required internal stages.

The installed `torch_npu` profiler has no operator-name whitelist in `_ExperimentalConfig`; isolation happens through the selected callable and the capture window. Input preparation and reference computation belong outside that callable, and the collector synchronizes before opening the profiler and before advancing steps. Do not run model forwards, unrelated operators, reference comparisons, random input generation, or all-operator loops inside the capture window. Source files and factories must also avoid unrelated kernel launches during simulation setup, especially where names overlap with the target. The loader selects the callable; it does not sandbox arbitrary workload code or automatically split a model.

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
