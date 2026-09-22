# 3. Architecture

**In one sentence:** `main.py` drives a pipeline of small, single-purpose
packages: data, models, federated training, the router, unlearning, and
evaluation.

## Repository layout

| Path | Responsibility |
|------|----------------|
| `main.py` | End-to-end experiment driver (train, forget, evaluate) |
| `unlearn_saved.py` | Forget a client from saved checkpoints |
| `configs/` | YAML experiment profiles |
| `data/` | Dataset loading, registry, and partitioning |
| `models/` | Model definitions and `build_model` |
| `federated/` | Client, server, aggregation rules, block partitioner |
| `router/` | Knowledge Router and its scoring functions |
| `unlearning/` | Erasable memory, structural detachment, verification metrics |
| `evaluation/` | Classification metrics and cost tracking |
| `experiments/` | Run matrix, aggregation, retraining baseline, paper-profile checks, metric backfill |
| `notebooks/` | Figure notebook for aggregated results |
| `tests/` | Unit tests |
| `docs/` | This documentation |

## How `main.py` runs an experiment

1. Load the YAML file, apply `--set` overrides, then environment variables and
   command-line flags.
2. Seed `random`, NumPy, and PyTorch with `training_seed`.
3. Create `results/<run-name>/` and save the resolved `config.yaml`.
4. Load the dataset through the registry, write `dataset_summary.json`.
   `--validate-data` stops here.
5. Split the rows into a global test set, a server reference set, and the
   client partitions.
6. Optionally compute class weights from the reference set.
7. Build the clients and the model; keep a copy of the initial model.
8. **Phase I:** `FederatedServer.train` with the router enabled.
9. Save `theta_s.pt`, `theta_eff.pt`, and `erasable_memory.pt`.
10. **Phase II:** structural detachment of the forget client, saved as
    `theta_unlearned.pt`.
11. Evaluate before and after unlearning on the test set, the retained
    clients' data, and the forget client's data, plus membership inference.
12. Optionally retrain without the forget client from the same initial model
    and compare.
13. Write `results.json`, including the compact `paper_metrics` block.

## Module dependencies

```text
main.py
 |-- data/          load rows -> partition among clients
 |-- models/        build the network
 |-- federated/     client, server, aggregation, block_partition
 |      |-- router/       (used by the server every round)
 |      `-- unlearning/   (ErasableMemory, effective model)
 |-- unlearning/    structural_detach, verification metrics
 |-- evaluation/    metrics, cost tracking
 `-- experiments/   retrain_baseline, paper_profile
```

The router and unlearning packages depend only on
`federated/block_partition.py` and standard libraries (PyTorch, NumPy,
scikit-learn), so they can be tested without any dataset.

## Equation-to-code map

| Eq. | What it defines | Code |
|-----|-----------------|------|
| 2 | Client update `Δ_i = θ_i − θ_eff` | `federated/client.py` (`local_update`) |
| 7 | Split an update into `K` blocks | `federated/block_partition.py` (`split`) |
| 8–10 | Agreement score | `router/agreement.py` |
| 11–13 | Usefulness score | `router/usefulness.py` |
| 14–16 | Redundancy score | `router/redundancy.py` |
| 17–20 | Leave-One-Client Stability (LOCS) | `router/locs.py` |
| 21–22 | Server objective and `L_LOCS` | `federated/server.py` (`_server_objective_step`), `router/locs.py` (`differentiable_locs_loss`) |
| 23–24 | Provisional score and audit schedule | `router/routing_score.py` |
| 25–27 | Sharedness, LOCS gate, final mask | `router/routing_score.py` |
| 28 | Shared / erasable split | `router/routing_score.py` (`split_block`) |
| 29 | Shared aggregation into `θ_s` | `federated/aggregation.py` (`router_shared_update`) |
| 30 | Erasable accumulation into `E_i` | `unlearning/erasable_memory.py` (`update`) |
| 31 | Effective model | `federated/server.py` (`theta_eff`), `unlearning/structural_detachment.py` |
| 34–36 | Structural detachment | `unlearning/structural_detachment.py` |

## Design principles

- **Dataset-agnostic.** Every loader returns the same three objects, so the
  federated code never sees dataset details ([Data](04-data.md)).
- **Model-agnostic.** The block partitioner works on parameter names and flat
  vectors, so the router does not depend on the network architecture.
- **Lossless split.** Shared part + erasable part equals the original update,
  exactly.
- **Unlearning is not training.** Detachment deletes stored tensors and
  rebuilds the effective model. It never runs gradient steps.
- **Reproducible runs.** The resolved configuration, dataset summary, and
  paper-profile check are saved with every run.
