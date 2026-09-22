# 9. Experiments

**In one sentence:** run many client-count and seed combinations, aggregate them
into mean and standard-deviation tables, draw figures, and rely on built-in
checks that stop non-paper runs from being mistaken for paper runs.

| Component | File |
|-----------|------|
| Paper-profile check | `experiments/paper_profile.py` |
| Run matrix | `experiments/run_matrix.py` |
| Aggregation | `experiments/aggregate_runs.py` |
| Metric backfill | `experiments/backfill_metrics.py` |
| Figures | `notebooks/paper_figures.ipynb` |

## Paper-profile check

After the data is loaded, `paper_alignment_summary` compares the resolved
configuration with the training profile declared in the manuscript. The result
is printed, and saved as `paper_alignment` in `dataset_summary.json` and
`results.json`:

```json
{ "matches_declared_paper_profile": true, "deviations": [] }
```

Each deviation is a readable sentence. What is checked:

| Area | Rule |
|------|------|
| Training | Participation 1.0, 15 rounds, 2 local epochs, batch size 64, learning rate 0.05 |
| Splits | Reference fraction 0.05, test fraction 0.20 |
| Model and blocks | `mlp` with `[128, 64]`, no dropout, `layer_group` with 4 groups |
| Router | All values in [Knowledge Router](06-router.md), including `lambda_s: 0.1` |
| Unlearning | Forget client 0 |
| Client count | 5, 10, or 20 |
| Optimizer extras | Momentum, weight decay, Nesterov, label smoothing, gradient clipping, and class-balanced loss must be off |
| Early stopping | Must be off (the paper runs all 15 rounds) |
| Data | No row cap, no categorical hashing, every configured row used, observed classes equal `expected_classes`, and a benign or normal class present |

The partition scheme and `beta` are not checked because the manuscript does not
specify them. The `synthetic` dataset is always reported as a smoke-test
fixture. The declared values are also tabulated in the [README](../README.md).

## Run matrix

Runs every client-count and seed combination sequentially, each as a separate
`main.py` process:

```bash
python -m experiments.run_matrix --config configs/edge_iiotset.yaml --data-path datasets/edge_iiotset --clients 5 10 20 --seeds 7 21 42 84 123
```

| Option | Meaning |
|--------|---------|
| `--config`, `--data-path` | Required |
| `--clients N ...`, `--seeds N ...` | Required lists; every client count is at least 2 |
| `--output-dir` | Output root (default `results`) |
| `--skip-existing` | Skip runs whose `results.json` already exists |
| `--no-retrain` | Skip the retraining reference (development only) |
| `--dry-run` | Print the commands without running them |

Run folders are named `<dataset>_n<clients>_seed<seed>`. An existing run is an
error unless `--skip-existing` is given. The seed list is a reproducibility
choice, not something the manuscript specifies.

## Aggregation

```bash
python -m experiments.aggregate_runs --output-dir results/<summary-name> results/<run1> results/<run2> ...
```

Aggregate one dataset and one client count at a time. The command checks that:

- all runs have the same configuration apart from the seeds (`seed`,
  `training_seed`, partition seed), `output_dir`, and derived class weights,
- training seeds are unique and at least two runs are given (the standard
  deviation is the sample SD),
- every required metric is present,
- every run **selected a deletion-safe checkpoint**, unless `--allow-unsafe`
  is given.

That last rule means a run must have used deletion-aware early stopping
(`federation.early_stopping`, see [Training](05-training.md)), because that is
what records `best_round` and the reference scores. The unmodified paper
profile trains all 15 rounds with early stopping off, so it has no selected
checkpoint and is rejected.

For a dataset without a benign class, the three attack-detection metrics are
optional and omitted from the summary. For any other dataset, a missing attack
metric is an error.

Outputs in `--output-dir`: `per_seed.csv`, `summary.csv`, `summary.json`,
`summary.md` ([Outputs](11-outputs.md#aggregate-outputs)). Run directories are
recorded relative to the repository root with `/` separators, so the files are
portable.

## Figures

`notebooks/paper_figures.ipynb` turns an aggregate folder into ten figures.

1. Set `FEDDETACH_RESULTS_DIR` to the aggregate folder that contains
   `per_seed.csv` (relative to the working directory or its parent, or an
   absolute path).
2. Run all cells from the repository root or from `notebooks/`.

It requires at least two runs with unique seeds, all deletion-safe. Each figure
is saved as a vector PDF and a 300-DPI PNG in `<aggregate>/figures/`, with a
`figure_manifest.csv`.

| Figure | Shows |
|--------|-------|
| 1 | Accuracy before, after, retained, and retrained |
| 2 | Macro-F1 before, after, and retrained |
| 3 | Per-seed accuracy before and after |
| 4 | Post-unlearning versus retraining accuracy |
| 5 | Attack precision, recall, and false-positive rate |
| 6 | Membership-inference AUC before, after, and retrained |
| 7 | Unlearning versus retraining time, and speedup |
| 8 | Shared and erasable share of routing decisions |
| 9 | Router diagnostic scores |
| 10 | Round-wise deletion safety (intact versus detached F1) |

Notes: several axis ranges, and the two threshold lines in Figure 10 (0.80
minimum detached F1, 0.05 maximum drop), are fixed values chosen for the
reference runs, so edit them if your results fall outside. Figure 5 prints
"Not defined" for datasets without a benign class. Install the notebook
dependencies with `requirements-notebook.txt`.

## Metric backfill

```bash
python -m experiments.backfill_metrics results/<run1> results/<run2>
```

Recomputes the evaluation from a run's saved checkpoints (`theta_eff.pt`,
`theta_unlearned.pt`, and `theta_retrain.pt` if present), its dataset, and its
`routing_log.csv`, then rewrites the metric fields and `paper_metrics` in
`results.json`. It needs the dataset at the path in the run's `config.yaml`
and is meant for runs created before some metrics existed.

## Reproducibility notes

- Use the same `--seed`, config, and data file to repeat a run.
- Do not mix runs that differ in dataset, configuration, or row cap.
- A run with `--max-rows` is always flagged as non-paper.
- Every run stores its resolved `config.yaml`, so the exact settings can be
  recovered later.
