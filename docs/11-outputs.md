# 11. Outputs

**In one sentence:** every run writes one self-contained folder, and every
aggregation writes four summary files.

## Run folder

`results/<run-name>/` (the root is `output_dir` or `--output-dir`):

| File | Written | Contents |
|------|---------|----------|
| `config.yaml` | Start | The resolved configuration (plus `resolved_class_weights` if class-balanced loss is on) |
| `dataset_summary.json` | After loading data | Data checks and the paper-profile result |
| `routing_log.csv` | Every round | One row per round, client, and block |
| `theta_s.pt` | After training | Shared model `θ_s` |
| `theta_eff.pt` | After training | Effective model before unlearning |
| `erasable_memory.pt` | After training, before deletion | All erasable memory, for later forget requests |
| `theta_unlearned.pt` | Phase II | Model after detaching the forget client |
| `theta_retrain.pt` | If retraining is enabled | Full-retraining reference model |
| `results.json` | End | All metrics (below) |

`--validate-data` writes only `config.yaml` and `dataset_summary.json`.

Checkpoints are PyTorch state dictionaries saved with `torch.save`. Load them
with `torch.load(path, map_location="cpu", weights_only=True)`.
`erasable_memory.pt` holds a dictionary with `version`, `partition_scheme`,
`block_ids`, `store` (client to block vectors), and `gates`.

## `dataset_summary.json`

| Field | Meaning |
|-------|---------|
| `name`, `samples`, `features`, `classes` | Dataset name and observed sizes |
| `class_names`, `class_counts` | Classes in index order and rows per class |
| `all_configured_rows_used` | `false` when `max_rows` capped the data |
| `matches_expected_class_set` | Observed classes equal `expected_classes` |
| `paper_alignment` | `matches_declared_paper_profile` and the list of `deviations` |

## `routing_log.csv`

One row per round, client, and block. With early stopping the file is rewritten
to match the restored best round.

| Column | Meaning |
|--------|---------|
| `round`, `client_id`, `block_id` | Which client-block pair, in which round |
| `agreement_score`, `usefulness_score` | Scores computed every round |
| `redundancy_score`, `locs_score` | Latest values (cached unless refreshed this round) |
| `provisional_sharedness` | `S̃`, the score used to decide auditing |
| `final_sharedness` | `S*`, after the LOCS gate |
| `routing_mask` | `m`, the fraction sent to the shared model |
| `routing_decision` | `shared` if `m ≥ 0.5`, otherwise `erasable` |
| `redundancy_refreshed`, `locs_refreshed` | Whether the pair was audited this round |
| `exact_usefulness_score`, `usefulness_approximation_error` | Only when `exact_usefulness_check` is on |

## `results.json`

| Group | Fields |
|-------|--------|
| Data | `dataset_summary`, `paper_alignment`, `class_names` |
| Quality | `global_before_unlearning`, `global_after_unlearning`, `retained_data_after_unlearning`, `forgotten_client_before`, `forgotten_client_after` (each a full [classification report](08-evaluation.md#classification-metrics)) |
| Privacy | `mia_auc_before_unlearning`, `mia_auc_after_unlearning` |
| Retraining | `retrain_seconds`, `retrain_global`, `retrain_forgotten_client`, `js_divergence_vs_retrain`, `js_distance_vs_retrain`, `parameter_distance_vs_retrain`, `unlearning_speedup_vs_retrain`, `mia_auc_retrain` (present when retraining is enabled) |
| Cost | `unlearning_seconds`, `erasable_memory_bytes_total`, `communication_bytes`, `server_routing_seconds`, `deletion_validation_seconds`, `server_overhead_seconds` |
| Router | `shared_ratio`, `erasable_ratio`, `audit_rate`, `agreement_score_mean`, `usefulness_score_mean`, `redundancy_score_mean`, `locs_stability_mean`, `usefulness_calibration_mae` |
| Objective | `task_loss_mean`, `locs_penalty_mean`, `total_loss_mean`, `weighted_locs_regularization_mean`, `locs_gradient_norm_mean`, `locs_gradient_nonzero_rounds`, `round_training_history` |
| Checkpoint selection | `rounds_executed`, `best_round`, `best_validation_score`, `best_deletion_validation_score`, `best_deletion_validation_drop`, `best_deletion_safe`, `best_deletion_client`, `deletion_validation_history` (the `best_*` fields are `null` without early stopping) |
| Summary | `paper_metrics` |

`paper_metrics` is the compact block used for tables. Its accuracy, macro-F1,
MCC, and attack metrics are measured on the **unlearned** model and the global
test set. It also holds `retain_accuracy`, the JS distance to retraining, the
three membership-inference AUCs, timing, communication and memory sizes, and
the router means. Attack fields are `null` for datasets without a benign class.

## Aggregate outputs

Written by `aggregate_runs` to its `--output-dir`:

| File | Contents |
|------|----------|
| `per_seed.csv` | One row per run: `seed`, `run_dir`, `deletion_safe`, then each metric |
| `summary.csv` | One row per metric: label, unit, `n`, `mean`, `std`, `min`, `max` |
| `summary.json` | Seeds, the per-run rows, and the summary |
| `summary.md` | The summary as a Markdown table |

The figure notebook adds `figures/` (PDF and PNG files plus
`figure_manifest.csv`) inside the same folder.
