# 4. Data

**In one sentence:** every dataset is loaded into the same three objects,
cleaned with one shared pipeline, and then split into a test set, a server
reference set, and non-IID client partitions.

| Item | File |
|------|------|
| Dataset registry | `data/registry.py` |
| Shared CSV pipeline | `data/datasense.py` (`load_configured_csv_dataset`) |
| Dataset adapters | `data/datasense.py`, `data/edge_iiotset.py`, `data/ciciot2025.py`, `data/synthetic.py` |
| Partitioning | `data/partition.py` |

## The loader contract

Every loader takes the configuration and returns:

| Object | Type | Meaning |
|--------|------|---------|
| `X` | float32 array, `(rows, features)` | Standardized numeric features |
| `y` | int64 array, `(rows,)` | Class index per row |
| `class_names` | list of strings | Class names in index order (sorted) |

`data/registry.py` maps a dataset name to its loader. `get_dataset(cfg)` looks
up `dataset.name`.

## Available datasets

| Name | Config | Source file | Target column | Classes |
|------|--------|-------------|---------------|---------|
| `synthetic` | `default.yaml` | Generated | Integer labels | Up to 8, named `benign`, `recon`, `dos`, ... |
| `datasense` | `datasense.yaml` | `attack_samples_10sec.csv` and `benign_samples_10sec.csv` | `label2` | 8: benign and 7 attack families |
| `edge_iiotset` | `edge_iiotset.yaml` | `DNN-EdgeIIoT-dataset.csv` (exactly one file) | `Attack_type` | 15: `Normal` and 14 attacks |
| `ciciot2025` | `ciciot2025.yaml` | `cleaned_final.csv` (exactly one file) | `label2` | 7 attack families, no benign class |

Notes:

- `synthetic` is a smoke-test fixture with the same shape as DataSense (66
  features by default). It is never a paper benchmark.
- `edge_iiotset` removes `Attack_label` so the binary label cannot leak into
  the features, and drops duplicate rows.
- `ciciot2025` has no benign traffic, so binary attack precision, recall, and
  false-positive rate are undefined for it ([Evaluation](08-evaluation.md)).
- The single-file adapters match one exact file name, so other CSVs extracted
  next to it are never concatenated.

## Preprocessing pipeline

The same steps run for every real dataset, in this order:

1. **Find files.** `--data-path` may be one CSV or a directory. In a directory,
   `csv_glob` selects files. With `allow_multiple_files: false` exactly one
   match is required.
2. **Read needed columns only.** Identifier and alternate-label columns are not
   read. Multiple files must share the same ordered column names.
3. **Drop duplicates** if `drop_duplicates` is true.
4. **Find the target.** Use `label_column`, or the first name in
   `label_candidates` (case-insensitive) found in the file. Rows with no label
   are dropped.
5. **Optional row cap.** `max_rows` takes a random sample (seeded). It is for
   development only and marks the run as non-paper.
6. **Normalize labels.** Strip whitespace, apply `category_map` if given, and
   compare the class set with `expected_classes`
   (`class_validation`: `error`, `warn`, or `ignore`).
7. **Select features.** Remove `drop_columns`, the target, alternate labels,
   and any column named like a candidate label. Drop remaining non-numeric
   columns, or hash them when `categorical_hashing.enabled` is true.
8. **Clean numbers.** Turn infinities into missing values, fill missing values
   with the column mean, then standardize to zero mean and unit variance.
9. **Encode classes** as integers in sorted-name order.

The loader prints the target column and the numeric feature columns, and warns
if a kept feature has a target-like name (`label`, `target`, `attack`,
`categor`, `class`). Read these lines in the `--validate-data` output before
training.

`--validate-data` writes `dataset_summary.json` with the row count, feature
count, class counts, and whether all configured rows were used.

## Partitioning

`build_partitions` in `data/partition.py` creates disjoint index sets:

```text
all rows -> 20% global test set   (federation.test_fraction)
         ->  5% server reference  (federation.ref_fraction)
         -> 75% split among clients
```

The **reference set** is held by the server, is disjoint from every client's
data, and is used for the router's signals, the server objective, and
checkpoint validation.

Client split schemes (`federation.partition.scheme`):

| Scheme | Behavior |
|--------|----------|
| `dirichlet` | For each class, split its rows across clients with proportions drawn from `Dirichlet(beta)`. Smaller `beta` means more skew. Retried up to 50 times until every client has at least `min_per_client` rows. |
| `shards` | Sort by label, cut into `2 × clients` shards, give each client two random shards. |
| `iid` | Uniform random split. |

For the `synthetic` dataset only, `rare_class_share` (default 0.9) of the
`rare_class` rows are moved to `rare_class_client` (default 0). That gives one
client a clearly attributable pattern for unlearning experiments.

## Things to know

- Standardization uses statistics of the **whole dataset**, computed before the
  split.
- No over-sampling, under-sampling, or class balancing is applied by default.
- The row split and Dirichlet draws use `federation.partition.seed`, so
  partitions stay identical while `training_seed` varies.
- `--clients` below 2 is rejected because leave-one-client routing needs at
  least two clients.

## Adding a dataset

See [Development](12-development.md#add-a-dataset).
