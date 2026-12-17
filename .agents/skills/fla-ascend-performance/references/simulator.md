# Single-kernel simulation and analysis

## 7. Apply the recorded retention choices

When optimization has ended and the final findings are recorded, delete each run marked `keep_artifacts: false` using its exact path:

```bash
python .agents/skills/fla-ascend-performance/scripts/cleanup_simulation.py \
  /path/to/run_TIMESTAMP --optimization-finished
```

The cleanup tool checks run identity and explicit cleanup authorization before deleting the entire run directory, including captures, snapshots, compiler dumps/cache, copied workload, metadata, and logs. It also accepts authorized profiling run paths. It refuses retained runs and shared parent directories. Do not invoke it while analysis or validation still needs those files. Also remove separately tracked temporary analysis/experiment files marked for deletion, including those from failed or rejected runs. Preserve final code and findings, original sources/workloads, pre-existing data, and runs marked for retention. Report any incomplete cleanup and make clear that deleted raw evidence is no longer available.
