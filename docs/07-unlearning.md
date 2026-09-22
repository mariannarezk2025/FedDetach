# 7. Unlearning

**In one sentence:** forgetting client `f` means deleting its erasable memory
`E_f` and rebuilding the effective model; nothing is trained.

| Component | File |
|-----------|------|
| Erasable memory | `unlearning/erasable_memory.py` |
| Structural detachment | `unlearning/structural_detachment.py` |
| Verification metrics | `unlearning/verification.py` (see [Evaluation](08-evaluation.md)) |
| Retraining comparison | `experiments/retrain_baseline.py` |
| Forgetting from saved files | `unlearn_saved.py` |

## Erasable memory

`ErasableMemory` stores each client's erasable knowledge as **block vectors**
(flat tensors keyed by block id), not as a separate network. Each client also
has a gate `g_i`, which is 1 by default. The server adds each round's
contribution `w_i · Δ_i^erase` to the client's stored vectors (Eq. 30).

| Method | What it does |
|--------|--------------|
| `update(client_id, blocks)` | Accumulate an erasable update |
| `get(client_id)` | Stored block vectors, or `None` |
| `gate(client_id)` | The gate `g_i` (1.0 if unset) |
| `active_clients()` | Clients whose gate is not 0 |
| `state_dict_of(client_id)` | `g_i · E_i` expanded to parameter shapes |
| `sum_active()` | `Σ g_i · E_i` over stored clients |
| `deactivate(client_id)` | Set `g_i = 0` (Eq. 35) |
| `delete(client_id)` | Remove `E_i` completely (Eq. 34) |
| `size_bytes(client_id=None)` | Storage cost in bytes |
| `state_dict()` / `load_state_dict()` | Save and restore; the loader checks the block ids and scheme match the model |

## Structural detachment

`unlearning/structural_detachment.py` has three functions:

| Function | Result |
|----------|--------|
| `effective_model(θ_s, memory)` | `θ_s + Σ g_i · E_i` (Eq. 31) |
| `preview_detach(θ_s, memory, i)` | `θ_eff` without `E_i`, **without changing** the memory (used for validation during training) |
| `structural_detach(θ_s, memory, i, mode)` | Performs the forget request and returns `(θ_eff^{-i}, seconds)` |

`mode` is `"delete"` (default; `E_i` is removed) or `"deactivate"` (gate set to
0; `E_i` stays stored but is excluded). The result is

```text
θ_eff^{-i} = θ_s + Σ_{j≠i} g_j · E_j        (Eq. 36)
```

The reported unlearning time covers only this function. There is no gradient
ascent, no retraining, no second redundancy analysis, and no distillation.

**What this does and does not guarantee.** Detachment removes exactly what the
router stored as erasable for client `i`. Anything the router sent to `θ_s`
remains. How close the result is to full retraining is therefore measured
empirically ([Evaluation](08-evaluation.md)), not assumed.

## Forgetting inside `main.py`

Phase II removes the client given by `unlearning.forget_client` (default 0,
must be between 0 and the number of clients minus 1) with `mode="delete"`. The
erasable memory is saved to `erasable_memory.pt` **before** this deletion, so
later requests are still possible.

## Forgetting later from saved files

```bash
python unlearn_saved.py --run-dir results/<run-name> --client-id 0
```

| Option | Meaning |
|--------|---------|
| `--run-dir` | Run folder (required) |
| `--client-id` | Client to forget (required) |
| `--mode` | `delete` (default) or `deactivate` |
| `--output` | Path for the unlearned model (default below) |

The script reads `config.yaml`, `theta_s.pt`, and `erasable_memory.pt` from the
run folder, infers the model dimensions from `theta_s.pt`, performs the
detachment, and writes:

- `theta_unlearned_client_<id>.pt` (or the `--output` path),
- `erasable_memory_after_client_<id>.pt`,
- a JSON summary on screen, including the unlearning time.

Each call starts from the run's original `erasable_memory.pt`; deletions are
not chained across calls. It fails with a clear error if the client has no
stored memory.

## Retraining comparison

`retrain_without` trains a **plain FedAvg** model (router off) on every client
except the forgotten one, from the same initial model and with the same
configuration. It is the gold-standard reference for evaluation and is not part
of the method. Its results appear as `retrain_*` fields, `theta_retrain.pt`, and
the speedup `retrain_seconds / unlearning_seconds`. Disable it with
`unlearning.run_retrain_baseline: false` (development only).
