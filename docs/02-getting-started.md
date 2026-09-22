# 2. Getting started

**In one sentence:** install the dependencies, run the tests, run a synthetic
smoke test, then validate and run a real dataset.

## Requirements

- Python 3.10 or newer.
- The packages in `requirements.txt`: numpy, pandas, PyYAML, pytest,
  scikit-learn, torch.
- Optional, for figures: `requirements-notebook.txt` (Jupyter, matplotlib,
  seaborn, nbconvert).

## Install

```bash
python -m venv .venv
# Activate: PowerShell   .venv\Scripts\Activate.ps1
#           Unix shell   source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest tests -q
```

All tests should pass. See [Development](12-development.md) for what they cover.

## Smoke test (no download)

The synthetic profile exercises the complete router and LOCS optimization:

```bash
python main.py --config configs/default.yaml --run-name smoke --clients 3 --set dataset.synthetic.n_samples=600 federation.rounds=1 federation.local_epochs=1 unlearning.run_retrain_baseline=false
```

A successful run finishes without non-finite values and reports a positive
`locs_gradient_norm` when `lambda_s > 0`. This checks the implementation only;
it is not a paper experiment.

## Run a real dataset

Download instructions for each dataset are in the [README](../README.md). Then
validate the data before training:

```bash
python main.py --config configs/edge_iiotset.yaml --data-path datasets/edge_iiotset --run-name edge_check --validate-data
python main.py --config configs/edge_iiotset.yaml --data-path datasets/edge_iiotset --clients 5 --seed 42 --run-name edge_n5_seed42
```

Replace the config and path for the other datasets:

| Dataset | Config | Data path |
|---------|--------|-----------|
| Edge-IIoTset | `configs/edge_iiotset.yaml` | `datasets/edge_iiotset` |
| DataSense CIC-IIoT-2025 | `configs/datasense.yaml` | `datasets/datasense` |
| CIC-IIoT-2025 Kaggle mirror | `configs/ciciot2025.yaml` | `datasets/ciciot2025` |

`--validate-data` loads and checks the dataset, writes `dataset_summary.json`,
and exits before training. Every run writes its files to
`results/<run-name>/` (see [Outputs](11-outputs.md)).

## Command-line options

Options override environment variables, which override the YAML file.

| Option | Purpose |
|--------|---------|
| `--config PATH` | YAML profile (default `configs/default.yaml`) |
| `--dataset NAME` | Override `dataset.name` (any registered dataset) |
| `--data-path PATH` | CSV file or extracted dataset directory |
| `--output-dir PATH` | Output root (default `results`) |
| `--run-name NAME` | Run folder name; alias `--tag` |
| `--clients N` | Number of clients (at least 2) |
| `--seed N` | Sets `seed`, `training_seed`, and the partition seed |
| `--max-rows N` | Development-only row cap; marks the run non-paper |
| `--validate-data` | Validate the dataset, write its summary, and exit |
| `--set a.b=value ...` | Extra YAML overrides; must come last |

Environment variables: `FEDDETACH_DATA_PATH`, `FEDDETACH_OUTPUT_DIR`.
Run names may contain letters, digits, `.`, `_`, `-` and must start with a
letter or digit. If omitted, a name with dataset, client count, seed, and a UTC
timestamp is generated.

## What to do next

| Goal | Where |
|------|-------|
| Forget a client from a finished run | [Unlearning](07-unlearning.md) |
| Run 5, 10, and 20 clients over several seeds | [Experiments](09-experiments.md) |
| Understand every setting | [Configuration](10-configuration.md) |
