# 12. Development

**In one sentence:** how to run the tests, where to plug in new datasets,
models, and block schemes, and how to fix the most common problems.

## Tests

All tests live in `tests/test_components.py`. `pytest.ini` sets
`pythonpath = .`, so run them from the repository root.

```bash
python -m pytest tests -q                                  # everything
python -m pytest tests/test_components.py::test_name -q     # one test
python -m pytest tests -q -k locs                          # by keyword
```

| Area | What the tests check |
|------|----------------------|
| Data loading | File and directory discovery; DataSense, Edge-IIoTset, and CIC-IIoT-2025 profiles (exact file, every row used, alternate labels removed, unexpected classes rejected, target-like features warned); deterministic hashing; label-preserving Dirichlet partition |
| Metrics | `Normal` recognized as the benign class; benign-class aliases; binary attack metrics undefined without a benign class |
| Paper profile | Row caps and the CIC-IIoT-2025 config are reported correctly |
| Aggregation | Sample standard deviation; only seed fields ignored when comparing configs; portable run directories; attack metrics skipped only without a benign class |
| Models and blocks | Residual MLP works with the partitioner and router; split and merge round-trip |
| Router signals | Agreement, usefulness, redundancy, and LOCS behave correctly in limiting cases; routing gates; the split is lossless; masks increase with the score; the audit schedule |
| Server objective | `lambda_s = 0` keeps the legacy update; `lambda_s > 0` sends gradients to `θ_s`; non-audit rounds add a zero LOCS term; deletion-aware checkpoints rank safe rounds first |
| Unlearning | Detachment removes exactly one client's contribution; deactivation gate; effective-model reconstruction; preview does not change memory; erasable-memory checkpoints round-trip |

## Extension points

### Add a dataset

1. Write `load_<name>(cfg)` returning `(X, y, class_names)` as described in
   [Data](04-data.md#the-loader-contract). For a single CSV, copy
   `data/edge_iiotset.py`, which calls `load_configured_csv_dataset`.
2. Register it in `data/registry.py` (`DATASETS`). The `--dataset` choices come
   from this dictionary.
3. Add a `dataset.<name>` profile to a config file.
4. To have runs checked against the paper profile, add the name to the set in
   `experiments/paper_profile.py`.
5. Add a test that builds a tiny CSV, following the existing loader tests.

### Add a model

Add a branch in `models/mlp.py` (`build_model`). The model must have no buffers
such as BatchNorm running statistics, because the partitioner covers only
parameters ([Training](05-training.md#models)).

### Add a block scheme

Add a branch in `BlockPartitioner.__init__` (`federated/block_partition.py`).
Fill `blocks` (block id to parameter names) and `block_module` (the layer whose
output LOCS observes; an empty string means "use the model output"). The router
and unlearning code only see block ids and flat vectors, so nothing else
changes.

### Add a verification metric

Add a function to `unlearning/verification.py` and register it in `VERIFIERS`.
Call it from `main.py` and store the value in `results.json`.

## Conventions

- No machine-specific absolute paths in code, configs, or outputs. Use paths
  relative to the repository root, or the file's own location.
- Keep equation references (`Eq. N`) in comments next to the code they describe.
- When you add a configuration key, document it in
  [Configuration](10-configuration.md); when you add an output field, document
  it in [Outputs](11-outputs.md).
- Generated data, results, checkpoints, and virtual environments are not source
  files; keep them out of the repository (see `.gitignore`).

## Troubleshooting

| Symptom | Cause and fix |
|---------|---------------|
| `No module named pytest` | Install the requirements: `python -m pip install -r requirements.txt` |
| `kaggle` is not recognized | Install the CLI: `python -m pip install kaggle` |
| `CERTIFICATE_VERIFY_FAILED` from the Kaggle CLI | Something re-signs HTTPS traffic. Run `python -m pip install pip-system-certs` |
| Edge-IIoTset download leaves only `DNN-EdgeIIoT-dataset.csv.zip` | The Kaggle CLI does not extract single-file downloads. Run `python -m zipfile -e datasets/edge_iiotset/DNN-EdgeIIoT-dataset.csv.zip datasets/edge_iiotset` |
| `No CSV files matched ...` | Wrong `--data-path`, or the exact file name is missing (single-file datasets need `DNN-EdgeIIoT-dataset.csv` or `cleaned_final.csv`) |
| `Expected exactly one paper dataset CSV` | More than one match; point `--data-path` at the file itself |
| `Target classes do not match the paper dataset` | Class names differ from `expected_classes`. Read the `--validate-data` output, then fix `category_map` or `expected_classes` |
| `Configured label_column ... is not present` | Set `label_column` to a real column, or use `label_candidates` |
| `Could not satisfy min_per_client` | Lower `min_per_client`, raise `beta`, or use fewer clients |
| `KeyError` when using `--set` | The parent key does not exist in the YAML; add it to the file first |
| `did not select a deletion-safe checkpoint` | Aggregation needs runs that used deletion-aware early stopping ([Experiments](09-experiments.md#aggregation)) |
| `FloatingPointError` | A loss, gradient, or parameter became non-finite; lower `lr` or check the data |
| Out of memory on a large CSV | The numeric table is held in memory. Close other programs. Use `--max-rows` only for development |
