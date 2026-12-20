# 5. Training

**In one sentence:** clients run ordinary local SGD, and the server turns their
updates into a shared model `θ_s` and per-client erasable memory `E_i` each
round.

| Component | File |
|-----------|------|
| Models | `models/mlp.py` |
| Block partitioner | `federated/block_partition.py` |
| Client | `federated/client.py` |
| Aggregation rules | `federated/aggregation.py` |
| Server | `federated/server.py` |

## Models

`build_model(cfg, in_dim, n_classes)` reads `model.name`:

| Name | Structure | Keys |
|------|-----------|------|
| `mlp` | Linear + ReLU layers (optional dropout), then a linear head | `hidden`, `dropout` |
| `residual_mlp` | Input layer, `n_blocks` LayerNorm residual blocks, linear head | `width`, `n_blocks`, `dropout` |

The paper profile uses `residual_mlp` with `width: 256`, `n_blocks: 3` and
`dropout: 0.1` (Section 6.1.2).

Models must have **no buffers** (for example BatchNorm running statistics).
Client updates are taken from the full state dict, but the partitioner only
covers parameters, so a buffer would break aggregation. `residual_mlp` uses
LayerNorm for this reason.

## Blocks

A **block** is one slice of a client update; the router scores and routes each
block separately (Eq. 7). `BlockPartitioner` converts between state-dict
updates and flat per-block vectors (`split` and `merge`).

| Scheme | Blocks |
|--------|--------|
| `layer` | One per layer that has parameters |
| `layer_group` | The layers divided into `n_groups` consecutive groups |
| `chunk` | The flattened parameter vector cut into `n_groups` equal chunks |

With the default MLP and `n_groups: 4`, `layer_group` gives **3 blocks**, one
per linear layer, because the network has only three such layers. For
`layer` and `layer_group`, the last layer of a block is the one whose output
LOCS observes. `chunk` has no aligned layer, so LOCS uses the model output.

## Client

`FederatedClient.local_update(model, theta_eff)` (Eq. 2):

1. Copy the model and load `θ_eff`.
2. Train for `local_epochs` over its private rows with SGD, batch size
   `batch_size`, cross-entropy loss.
3. Return `Δ_i = θ_local − θ_eff` and its sample count `n_i`.

Only the update leaves the client. Optional, non-paper settings:
`momentum`, `weight_decay`, `nesterov`, `label_smoothing`, `grad_clip_norm`,
and class weights ([Configuration](10-configuration.md)).

## Aggregation rules

| Function | Formula |
|----------|---------|
| `client_weights` | `w_i = n_i / Σ n_j` |
| `fedavg` | `θ ← θ + Σ w_i · Δ_i` |
| `router_shared_update` | `θ_s ← θ_s + Σ w_i · Δ_i^shared` (Eq. 29) |

## Server round

`FederatedServer.run_round` performs these steps:

1. **Select clients.** Sample `round(participation × N)` clients (at least
   one) without replacement.
2. **Local training.** Each selected client returns `Δ_i` and `n_i`; compute
   `w_i`. Communication cost is recorded.
3. **Route.** The router scores every client-block pair and splits each update
   ([Knowledge Router](06-router.md)).
4. **Update the shared model.** Add the weighted shared parts to `θ_s`
   (Eq. 29).
5. **Server objective step.** Apply the LOCS-aware correction described below.
6. **Update erasable memory.** `E_i ← E_i + w_i · Δ_i^erase` (Eq. 30).
7. **Log.** Append routing records to `routing_log.csv` and record round
   metrics. A non-finite loss, gradient, or parameter raises
   `FloatingPointError`.

The next round starts from `θ_eff = θ_s + Σ g_i E_i` (Eq. 31).

### Server objective step

When `router.lambda_s > 0`, the server reduces

```text
L_total = L_task + λ_s · L_LOCS
```

on the reference set. `L_task` is the cross-entropy of the next FedAvg
candidate; `L_LOCS` is the differentiable LOCS distance over the audited
client-block pairs of this round (zero, but still graph-connected, on rounds
with no audit). Gradients are taken with respect to copies of `θ_s`, and the
already-routed state is moved by `− lr · gradient` using `federation.lr`.

When `lambda_s` is `0`, this step is skipped and `θ_s` keeps the routed update.
LOCS is still measured and still gates routing.

### Plain FedAvg mode

`FederatedServer(..., use_router=False)` aggregates full updates with FedAvg
and keeps no erasable memory. It is a separate code path, used for the
retraining baseline ([Unlearning](07-unlearning.md)).

## Early stopping and checkpoint selection

Disabled by default in code; the paper configs enable it, because the paper
reports the checkpoint chosen by deletion-aware early stopping within at most
40 rounds. When
`federation.early_stopping.enabled` is true, after every round the server
scores `θ_eff` on the reference set (metric `monitor`, default `f1_macro`) and
keeps the best round, stopping after `patience` rounds without improvement once
`min_rounds` have run.

With `early_stopping.deletion_aware.enabled`, the server also **previews the
deletion** of each chosen client (`preview_detach`, no state changes) and
scores the detached model on the reference set. A checkpoint is *safe* if:

- the intact score is at least `min_pre_score`,
- the detached score is at least `min_post_score`, and
- the drop from intact to detached is at most `max_drop`.

Safe checkpoints always beat unsafe ones. Within a safety class, the
worst-client detached score decides, and the intact score breaks ties. On
finish, the best round's `θ_s`, erasable memory, router caches, and routing
records are restored, and `routing_log.csv` is rewritten to match.

## Recorded diagnostics

Each round stores `task_loss`, `locs_penalty`, `total_loss`,
`locs_gradient_norm`, `total_gradient_norm`, `server_objective_applied`, and
the routing means (agreement, usefulness, redundancy, stability, shared ratio,
erasable ratio, audit rate). They appear in `results.json` under
`round_training_history` ([Outputs](11-outputs.md)).
