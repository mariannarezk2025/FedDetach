# 10. Configuration

**In one sentence:** an experiment is one YAML file, optionally adjusted from
the command line, and the resolved result is saved with every run.

## Files provided

| File | Purpose |
|------|---------|
| `configs/default.yaml` | Synthetic smoke test; fast, never a paper benchmark |
| `configs/datasense.yaml` | DataSense CIC-IIoT-2025, paper profile |
| `configs/edge_iiotset.yaml` | Edge-IIoTset, paper profile |
| `configs/ciciot2025.yaml` | CIC-IIoT-2025 Kaggle mirror, paper training profile |

The training, model, block, and router sections are identical in the three real
dataset files. Only the `dataset` section differs.

## Precedence

Later steps win:

1. The YAML file (`--config`).
2. `--set a.b=value ...` overrides. The value is parsed as YAML. The parent
   keys must already exist in the file. `--set` takes everything after it, so
   put it **last** on the command line.
3. Environment variables `FEDDETACH_DATA_PATH` and `FEDDETACH_OUTPUT_DIR`.
4. Explicit flags: `--dataset`, `--seed`, `--clients`, `--data-path`,
   `--max-rows`, `--output-dir`.

## Top level

| Key | Default | Meaning |
|-----|---------|---------|
| `seed` | required | Seeds synthetic data, row-cap sampling, and is the fallback for the other seeds |
| `training_seed` | `seed` | Seeds model initialization and training randomness |
| `output_dir` | `results` | Root folder for run folders |
| `experiment_profile` | none | Descriptive label only; not read by the code |

`--seed` sets `seed`, `training_seed`, and `federation.partition.seed` together.

## `dataset`

`dataset.name` selects the dataset; the settings live under `dataset.<name>`.

### Real datasets (`datasense`, `edge_iiotset`, `ciciot2025`)

| Key | Default | Meaning |
|-----|---------|---------|
| `path` | none | CSV file or directory; usually given with `--data-path` |
| `csv_glob` | `*.csv` | Pattern or list of patterns used inside a directory |
| `allow_multiple_files` | `true` | If `false`, exactly one file must match |
| `label_column` | auto | Target column; if empty, the first of `label_candidates` present |
| `label_candidates` | `[]` | Candidate target names (case-insensitive) |
| `alternate_label_columns` | `[]` | Other label columns, never used as features |
| `drop_columns` | `[]` | Identifier, timestamp, address, and payload columns to remove |
| `expected_classes` | none | The class set the paper dataset should have |
| `class_validation` | `error` | On mismatch: `error`, `warn`, or `ignore` (always a warning when `max_rows` is set) |
| `category_map` | none | Map raw label text to the expected name |
| `drop_duplicates` | `false` | Remove duplicate rows (`true` for Edge-IIoTset) |
| `max_rows` | `null` | Development-only random row cap; marks the run non-paper |
| `categorical_hashing.enabled` | `false` | Hash non-numeric columns instead of dropping them (non-paper) |
| `categorical_hashing.columns` | all non-numeric | Columns to hash |
| `categorical_hashing.n_features` | `96` | Number of hashed features |
| `window_seconds` | none | Informational note in `datasense.yaml`; not read by the code |

### `synthetic`

| Key | Meaning |
|-----|---------|
| `n_samples`, `n_features`, `n_classes` | Size of the generated data |
| `class_sep` | Distance between class centers (default 1.5) |
| `rare_class` | Class moved mostly onto one client; see `partition` below |

## `federation`

| Key | Paper value | Meaning |
|-----|-------------|---------|
| `n_clients` | 5, 10, 20 | Number of clients (at least 2) |
| `participation` | 1.0 | Fraction of clients sampled each round |
| `rounds` | 40 | Maximum communication rounds |
| `local_epochs` | 2 | Local epochs per round |
| `batch_size` | 64 | Local batch size |
| `lr` | 0.05 | SGD learning rate for clients, and for the server correction step |
| `ref_fraction` | 0.05 | Share of rows for the server reference set |
| `test_fraction` | 0.20 | Share of rows for the global test set |

### `federation.partition`

| Key | Default | Meaning |
|-----|---------|---------|
| `scheme` | required | `dirichlet`, `shards`, or `iid` |
| `beta` | required for `dirichlet` | Dirichlet concentration; smaller means more skew |
| `min_per_client` | required for `dirichlet` | Minimum rows per client |
| `seed` | `seed` | Seed for the split and partition |
| `rare_class_client` | `0` | Synthetic only: client that receives the rare class |
| `rare_class_share` | `0.9` | Synthetic only: share of the rare class moved |

### Optimizer and loss settings

The paper profile turns on Nesterov momentum and the class-weighted loss.
Weight decay, label smoothing and gradient clipping are not part of it, and
turning any of them on marks the run as non-paper.

| Key | Default | Paper value | Meaning |
|-----|---------|-------------|---------|
| `momentum`, `nesterov` | `0`, `false` | `0.9`, `true` | Client SGD momentum |
| `weight_decay` | `0` | `0` | Client weight decay |
| `label_smoothing` | `0` | `0` | Label smoothing in client and server losses |
| `grad_clip_norm` | `0` | `0` | Gradient clipping for clients and the server step (0 disables) |
| `class_balanced_loss` | `false` | `true` | Weight the loss by class rarity, using reference-set counts |
| `class_weight_power` | `0.25` | `0.25` | Exponent of the class weights |
| `class_weight_max` | `3.0` | `3.0` | Cap on a class weight |
| `resolved_class_weights` | derived | derived | Written by `main.py`; do not set by hand |

### `federation.early_stopping`

Off by default in code and on in the paper configs (deletion-aware); see [Training](05-training.md#early-stopping-and-checkpoint-selection).

| Key | Default | Meaning |
|-----|---------|---------|
| `enabled` | `false` | Turn on best-round selection |
| `monitor` | `f1_macro` | Reference-set metric to maximize |
| `patience` | `6` | Rounds without improvement before stopping |
| `min_rounds` | `10` | Rounds to run before stopping is allowed |
| `min_delta` | `0.0` | Smallest change counted as an improvement |
| `deletion_aware.enabled` | `false` | Also preview client deletion when choosing a round |
| `deletion_aware.monitor` | same as `monitor` | Metric for the detached model |
| `deletion_aware.min_pre_score` | `0.0` | Minimum intact score for a safe round |
| `deletion_aware.min_post_score` | `0.0` | Minimum detached score for a safe round |
| `deletion_aware.max_drop` | no limit | Maximum intact-to-detached drop |
| `deletion_aware.clients` | `forget_client` | `forget_client`, `all`, or a list of client ids |

## `model`

| Key | Default | Meaning |
|-----|---------|---------|
| `name` | required | `mlp` or `residual_mlp` |
| `hidden` | required for `mlp` | Hidden layer sizes, for example `[128, 64]` |
| `dropout` | `0.0` (`mlp`), `0.1` (`residual_mlp`) | Dropout rate |
| `width` | `256` | `residual_mlp` width |
| `n_blocks` | `3` | `residual_mlp` residual blocks |

## `blocks`

| Key | Meaning |
|-----|---------|
| `scheme` | `layer`, `layer_group`, or `chunk` ([Training](05-training.md#blocks)) |
| `n_groups` | Number of groups or chunks (4 in the paper profile) |

## `router`

Keys `alpha`, `tau`, `kappa`, `eta`, `gamma_u`, `gamma_s`, `epsilon`, `T_R`,
`delta`, `lambda_s`, and `exact_usefulness_check` are described in
[Knowledge Router](06-router.md#parameters). `lambda_s` defaults to 0 if
omitted.

## `unlearning`

| Key | Default | Meaning |
|-----|---------|---------|
| `forget_client` | required | Client id removed in Phase II (0 to `n_clients − 1`) |
| `run_retrain_baseline` | `true` | Also run the full-retraining reference |
