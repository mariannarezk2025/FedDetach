# FedDetach

FedDetach is a removability-aware federated-learning implementation for
client-level structural unlearning. During training, a server-side Knowledge
Router separates every client update into:

- a persistent shared representation, `theta_s`; and
- a client-attributable erasable component, `E_i`.

Routing uses agreement, usefulness, redundancy, and Leave-One-Client
Stability (LOCS). LOCS has both roles described in the manuscript: it is a
multiplicative routing gate and a differentiable server-side objective,

```text
L_total = L_task + lambda_s * L_LOCS
```

with the paper default `lambda_s: 0.1`. A deletion request removes the selected
client's erasable component without post-request optimization.

## What is included

- Full FedDetach training, selective auditing, structural detachment, and
  persistent erasable memory.
- A differentiable LOCS objective whose gradient reaches `theta_s`.
- Full-retraining comparison from the same initialization.
- Dataset adapters for DataSense CIC-IIoT-2025, its Kaggle `cleaned_final.csv`
  mirror, and Edge-IIoTset.
- Configurations matching the experimental settings declared in Section 6.1
  of the manuscript.
- Runs with any valid client count, including the paper's 5, 10, and 20-client
  settings.
- Per-round routing/loss diagnostics, aggregate statistics, and plotting tools.

The ablation (Table 11) and sensitivity (Tables 12 and 13) sweeps are
included under `experiments/`. The external federated-unlearning baselines of
Table 3 (FedEraser, PGA, FedSGT, FUSED) are not included in this repository.

## Documentation

Component-by-component documentation is in [`docs/`](docs/README.md): overview,
architecture, data, training, the Knowledge Router, unlearning, evaluation,
experiments, configuration reference, outputs, development notes, and a
glossary.

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Activate the environment using the command appropriate for your shell, then
run the tests:

```bash
python -m pytest tests -q
```

Notebook dependencies are optional:

```bash
python -m pip install -r requirements-notebook.txt
```

## Quick smoke test

The synthetic profile exercises the complete router and LOCS optimization
without downloading a dataset:

```bash
python main.py --config configs/default.yaml --run-name smoke --clients 3 --set dataset.synthetic.n_samples=600 federation.rounds=1 federation.local_epochs=1 unlearning.run_retrain_baseline=false
```

This is an implementation check, not a paper experiment. A successful run
must finish without non-finite values and report a positive
`locs_gradient_norm` when `lambda_s > 0`.

## Dataset 1: Edge-IIoTset

Source: [Edge-IIoTset on Kaggle](https://www.kaggle.com/datasets/mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot).
The paper citation is Ferrag et al., *IEEE Access* 10 (2022), DOI
[`10.1109/ACCESS.2022.3165809`](https://doi.org/10.1109/ACCESS.2022.3165809).

Install the Kaggle CLI in the active environment (`python -m pip install
kaggle`; if it asks for credentials, run `kaggle auth login`), then download
only the DNN file used by the paper profile (about 1.2 GB extracted). The
current CLI does not extract single-file (`-f`) downloads, even with
`--unzip`, so the file arrives as a `.zip` and needs a second step:

```bash
kaggle datasets download -d mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot -f "Edge-IIoTset dataset/Selected dataset for ML and DL/DNN-EdgeIIoT-dataset.csv" -p datasets/edge_iiotset
python -m zipfile -e datasets/edge_iiotset/DNN-EdgeIIoT-dataset.csv.zip datasets/edge_iiotset
```

`datasets/edge_iiotset/DNN-EdgeIIoT-dataset.csv` should now exist (1,217,413,981
bytes); the `.zip` can be deleted. The loader only matches the exact CSV name,
so a leftover `.zip` is ignored.

If the CLI fails with `CERTIFICATE_VERIFY_FAILED` (typical behind antivirus or
proxy HTTPS inspection), run `python -m pip install pip-system-certs` so Python
trusts the operating system's certificates.

Do not point the loader at every CSV in the archive. It contains raw
per-attack files and a smaller ML subset in addition to the selected DNN file.
The adapter recursively locates exactly `DNN-EdgeIIoT-dataset.csv`, uses
`Attack_type` as the 15-class target, and removes `Attack_label` to prevent
target leakage.

Validate the full file before training:

```bash
python main.py --config configs/edge_iiotset.yaml --data-path datasets/edge_iiotset --run-name edge_data_check --validate-data
```

Run one full five-client experiment:

```bash
python main.py --config configs/edge_iiotset.yaml --data-path datasets/edge_iiotset --clients 5 --seed 42 --run-name edge_iiotset_n5_seed42
```

## Dataset 2: DataSense CIC-IIoT-2025

The authoritative source is the
[Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/iiot-dataset-2025.html).
The dataset paper is Firouzi et al., *Electronics* 14(20), 4095 (2025), DOI
[`10.3390/electronics14204095`](https://doi.org/10.3390/electronics14204095).

### Paper-compatible data

The manuscript evaluates benign traffic plus seven attack families. The
configuration therefore expects a matched 10-second pair:

```text
attack_data/attack_samples_10sec.csv
benign_data/benign_samples_10sec.csv
```

These files are available from the official release and from the larger
[DataSense CSV mirror](https://www.kaggle.com/datasets/baderbotaiban/cic-iiot-2025-datasense-csv-mirror).
Keep both below one extraction directory; the configuration selects only this
matched temporal window and does not mix the 1- through 10-second variants.

```bash
kaggle datasets download -d baderbotaiban/cic-iiot-2025-datasense-csv-mirror -p datasets/datasense --unzip
python main.py --config configs/datasense.yaml --data-path datasets/datasense --run-name datasense_data_check --validate-data
python main.py --config configs/datasense.yaml --data-path datasets/datasense --clients 5 --seed 42 --run-name datasense_n5_seed42
```

The manuscript does not state the temporal window. This repository makes the
10-second choice explicit because the inspected combined file uses that
window. If another window was used for the reported tables, update the two
patterns and `window_seconds` in `configs/datasense.yaml`, then regenerate all
results.

## Dataset 3: CIC-IIoT-2025 Kaggle mirror

Source: [CIC-IIoT-2025 on Kaggle](https://www.kaggle.com/datasets/muhammadirfan4/cic-iiot-2025).
It ships one `cleaned_final.csv` with seven attack families and no benign
records. `configs/ciciot2025.yaml` handles it like Edge-IIoTset: the adapter
recursively locates exactly `cleaned_final.csv`, uses every row
(`max_rows: null`, no row subset), and applies the same preprocessing and
paper training profile.

```bash
kaggle datasets download -d muhammadirfan4/cic-iiot-2025 -p datasets/ciciot2025 --unzip
python main.py --config configs/ciciot2025.yaml --data-path datasets/ciciot2025 --run-name ciciot2025_data_check --validate-data
python main.py --config configs/ciciot2025.yaml --data-path datasets/ciciot2025 --clients 5 --seed 42 --run-name ciciot2025_n5_seed42
```

The complete file has 60,525 rows and 94 columns in the DataSense schema. The
target is `label2` (`dos` 20,785, `ddos` 20,680, `recon` 9,239, `mitm` 4,511,
`malware` 3,404, `web` 1,542, `bruteforce` 364); the other label columns,
identifiers, and string fields are excluded, leaving 71 numeric features. Run
the validation step first: it prints the detected target and feature columns
and writes `dataset_summary.json`. If a later version of the file renames the
target or classes, set `label_column` or add a `category_map` (raw label to
expected name) under `dataset.ciciot2025`.

Without benign examples, binary attack precision, recall, and false-positive
rate are undefined and stored as `null`. The aggregator omits them and the
notebook's Figure 5 says so. Every run is also recorded as a deviation from
the paper profile (`matches_declared_paper_profile: false` in
`dataset_summary.json`), because the paper's DataSense benchmark includes
benign traffic. Do not aggregate these runs with paper-compatible DataSense
runs.

## Paper-aligned preprocessing

The real-dataset configurations apply the same declared pipeline to every
dataset profile:

1. Select the intended CSV file or matched CSV pair.
2. Use the multiclass target and remove alternate label columns.
3. Remove identifiers, timestamps, addresses, ports, payloads, and other
   metadata listed in the dataset profile.
4. Exclude remaining nonnumeric predictors; categorical hashing is disabled.
5. Convert non-finite numerical values to missing values, mean-impute, and
   standardize to zero mean and unit variance.
6. Use all rows by default (`max_rows: null`) with no over/undersampling or
   synthetic class balancing.
7. Reserve 20% for global testing, 5% for the server reference set, and
   distribute the remaining 75% among clients using the configured non-IID
   partition.

Every run records its observed row count, feature count, class names, class
counts, full-data status, and paper-profile deviations in
`dataset_summary.json`. A row cap is allowed only as an explicit development
override:

```bash
python main.py --config configs/edge_iiotset.yaml --data-path datasets/edge_iiotset --max-rows 5000 --run-name edge_loader_smoke --validate-data
```

Such a run is automatically marked as non-paper-aligned.

## Declared paper training profile

| Setting | Value |
|---|---:|
| Client counts | 5, 10, 20 |
| Client participation | 100% |
| Communication rounds | at most 40, deletion-aware early stopping |
| Local epochs | 2 |
| Batch size | 64 |
| Optimizer | SGD, Nesterov momentum 0.9 |
| Learning rate | 0.05 |
| Task loss | class-weighted cross-entropy |
| Model | residual MLP: 256-unit input layer (GELU), 3 residual blocks (2 × 256 GELU, dropout 0.1, skip, LayerNorm), linear head |
| Parameter blocks `K` | 4 (layer groups) |
| `alpha` | 0.5 |
| `tau` | 0.15 |
| `kappa` | 12 |
| `delta` | 0.05 |
| `T_R` | 5 |
| `gamma_u` / `gamma_s` | 50 / 10 |
| `eta` / `epsilon` | 1 / 1e-8 |
| `lambda_s` | 0.1 |
| Forget client | 0 |

The manuscript specifies non-IID partitioning and five independent runs but
does not give the partition algorithm, its concentration parameter, or the
five numerical seeds. This repository retains and exposes the existing
label-Dirichlet choice (`beta: 0.5`). Any reported paper result must also state
the actual seeds used.

## Run 5, 10, and 20 clients

Run one dataset across the complete client-count/seed matrix with the portable
Python runner. The seed list below is an explicit reproducibility choice; it is
not supplied by the manuscript.

```bash
python -m experiments.run_matrix --config configs/datasense.yaml --data-path datasets/datasense --clients 5 10 20 --seeds 7 21 42 84 123
python -m experiments.run_matrix --config configs/edge_iiotset.yaml --data-path datasets/edge_iiotset --clients 5 10 20 --seeds 7 21 42 84 123
python -m experiments.run_matrix --config configs/ciciot2025.yaml --data-path datasets/ciciot2025 --clients 5 10 20 --seeds 7 21 42 84 123
```

The runner executes sequentially and includes the full-retraining reference.
Use `--dry-run` to inspect commands or `--skip-existing` to leave completed
runs untouched. `--no-retrain` is available for development only and does not
produce a paper-complete evaluation.

## Aggregate repeated runs

Aggregate each dataset and client count separately; the aggregator rejects
incompatible configurations and duplicate seeds.

```bash
python -m experiments.aggregate_runs --output-dir results/datasense_n5_summary results/datasense_n5_seed7 results/datasense_n5_seed21 results/datasense_n5_seed42 results/datasense_n5_seed84 results/datasense_n5_seed123
```

The output directory contains `per_seed.csv`, `summary.csv`, `summary.json`,
and `summary.md`. Repeat the command for 10 and 20 clients and for
Edge-IIoTset.

For figures, point the notebook at any aggregate directory through the
`FEDDETACH_RESULTS_DIR` environment variable and open
`notebooks/paper_figures.ipynb`.

## Ablation and sensitivity sweeps (DataSense, 5 clients)

Three scripts vary the router on `configs/datasense.yaml` with data from
`datasets/datasense` (override with `--config` / `--data-path`), over seeds
7, 21, 42, 84, 123. Run the 5-client default first; the scripts take it from
`--baseline-dir` as the full-model / default row.

```bash
python -m experiments.run_matrix --config configs/datasense.yaml --data-path datasets/datasense --clients 5 --seeds 7 21 42 84 123

python experiments/run_ablation_sweep.py --baseline-dir results --reuse-retrain --jobs 3
python experiments/run_tau_sweep.py      --baseline-dir results --reuse-retrain --jobs 3
python experiments/run_routing_sweep.py  --baseline-dir results --reuse-retrain --jobs 3
```

| Script | Varies | Output (`results/...`) |
|---|---|---|
| `run_ablation_sweep.py` | w/o Agreement (`alpha=0`), w/o Usefulness (`alpha=1`), w/o Redundancy (R = 1), w/o LOCS (I = 1, `lambda_s=0`), Random Routing | `ablation_datasense_n5/ablation_summary.csv`, `ablation_per_seed.csv` |
| `run_tau_sweep.py` | `router.tau` in 0.05, 0.10, 0.20, 0.25 (default 0.15 from the baseline) | `tau_sweep_datasense_n5/tau_sweep_summary.csv`, `tau_sweep_per_seed.csv` |
| `run_routing_sweep.py` | one at a time: K (`blocks.n_groups`) 1, 2, 3, 6; `router.T_R` 3, 7; `router.delta` 0.03, 0.08 | `routing_sweep_datasense_n5/routing_sweep_summary.csv`, `routing_sweep_per_seed.csv` |

Every run uses `--seed`, so its client partition matches the baseline run with
the same seed. `--reuse-retrain` loads that baseline's `theta_retrain.pt`
(set through `unlearning.retrain_checkpoint`) instead of retraining; this is
valid because retraining never uses the router. Random Routing shares each
block with probability equal to the full model's mean shared ratio in
`--baseline-dir`, or `--random-shared-prob P`. The component ablations are
selected with `router.ablation` (`none`, `no_redundancy`, `no_locs`,
`random`) and are not part of the paper method.

Finished runs are skipped, so a sweep can be stopped and restarted.
`--aggregate-only` rebuilds the CSVs from finished runs; `--seeds`,
`--variants`, `--taus`, `--K`, `--T-R`, `--delta` and `--jobs` change what is
run.

## Runtime options

Command-line options take precedence over environment variables and YAML.

| Option | Purpose |
|---|---|
| `--data-path PATH` | CSV file or extracted dataset directory |
| `--output-dir PATH` | Output root; defaults to `results` |
| `--run-name NAME` | Portable run directory name |
| `--clients N` | Number of clients |
| `--seed N` | Training and partition seed |
| `--max-rows N` | Explicit non-paper development cap |
| `--validate-data` | Validate/load data and exit before training |
| `--set a.b=value ...` | Additional YAML overrides |

`FEDDETACH_DATA_PATH` and `FEDDETACH_OUTPUT_DIR` are supported when the
corresponding command-line option is omitted. If no run name is supplied, a
unique dataset/client/seed/timestamp name is generated.

## Outputs

Each run writes:

- `config.yaml`: frozen resolved experiment configuration;
- `dataset_summary.json`: observed dataset and alignment checks;
- `results.json`: predictive, unlearning, cost, routing, and LOCS metrics;
- `routing_log.csv`: client/block routing decisions;
- `theta_s.pt` and `theta_eff.pt`: shared and effective checkpoints;
- `erasable_memory.pt`: client-attributable components;
- `theta_unlearned.pt`: detached model; and
- `theta_retrain.pt`: full-retraining reference when enabled.

`results.json` includes `task_loss_mean`, `locs_penalty_mean`,
`total_loss_mean`, `locs_gradient_norm_mean`, and per-round histories. With
`lambda_s: 0`, the server follows the legacy routed task-only update while LOCS
can still be measured and used by the router. With `lambda_s > 0`, the tests
and run logs verify a nonzero LOCS gradient contribution to `theta_s` on
audited rounds.

Structural detachment can also be applied later to a saved run:

```bash
python unlearn_saved.py --run-dir results/<run-name> --client-id 0
```

## Repository layout

```text
configs/       paper and smoke-test YAML profiles
data/          dataset registry, adapters, and partitioning
docs/          component documentation (start with docs/README.md)
evaluation/    predictive and cost metrics
experiments/   run matrix, aggregation, retraining reference, ablation/sensitivity sweeps
federated/     clients, server, aggregation, and block partitioning
models/        tabular model definitions
notebooks/     parameterized publication figures
router/        routing signals, masks, and differentiable LOCS
tests/         architecture and regression tests
unlearning/    erasable memory, detachment, and verification
```

Downloaded datasets, virtual environments, generated results, checkpoints,
and executed notebooks are intentionally excluded from source control. Dataset
licenses apply independently; do not redistribute the archives with this
repository. This repository currently has no project license, so choose and
add one before public distribution.

## Reproducibility note

The supplied real-data configs (`configs/datasense.yaml`,
`configs/edge_iiotset.yaml`) follow Section 6.1 of the manuscript: full
selected files, non-numeric fields dropped, residual MLP, SGD with Nesterov
momentum, class-weighted cross-entropy, up to 40 rounds with deletion-aware
early stopping, and `tau=0.15`. `experiments/paper_profile.py` checks every
run against this profile and records any deviation in `dataset_summary.json`.
Results from earlier local artifacts (100,000-row subsets, categorical hashing,
the plain MLP, Adam, weight decay or gradient clipping) do not use this profile
and should not be combined with runs of it.

The prediction JS metric reported in the paper tables
(`paper_metrics.prediction_js_distance_to_retrain`) is the Jensen–Shannon
distance, the square root of the JS divergence. The divergence is also saved
as `prediction_js_divergence_to_retrain`.
