# experiments/

One subfolder per experiment run, e.g. `exp_001_baseline_gcn/`,
`exp_002_ablation_no_env_features/`. Each subfolder should contain:
- the exact config snapshot used (copy of configs/*.yaml at run time)
- a short README noting the hypothesis being tested and the result
- `outputs/` (gitignored) for checkpoints/logs

This keeps `results/` reserved for the cleaned-up figures/tables that
actually go in the thesis, separate from the raw experimental trail.
