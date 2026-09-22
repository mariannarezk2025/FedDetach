# 1. Overview

**In one sentence:** FedDetach separates what each client teaches the model
into a part the model keeps and a part that belongs to that client alone, so a
client can be removed later by deleting its own part.

## The problem

Federated learning builds one model from many clients' private data. When a
client asks to be forgotten (*client-level unlearning*), the standard answer is
to retrain the model without that client. That is correct but slow.

## The idea

FedDetach decides **during training** which knowledge is safe to share and
which belongs to a single client:

| Part | Symbol | Meaning | Lifetime |
|------|--------|---------|----------|
| Shared model | `θ_s` | Knowledge that several clients support | Permanent |
| Erasable memory | `E_i` | Knowledge mostly supplied by client `i` | Until client `i` is deleted |

Deleting client `i` only removes `E_i`. There are no gradient steps and no
retraining.

Clients always train from the **effective model**:

```text
θ_eff = θ_s + Σ_i g_i · E_i        (g_i = 1 while client i is active)
```

## One training round

```text
                 θ_eff  =  θ_s + Σ g_i · E_i
                              |
          +-------------------+-------------------+
          v                   v                   v
      Client 1            Client 2     ...     Client N      local SGD
          |                   |                   |          -> update Δ_i
          +-------------------+-------------------+
                              v
                      Knowledge Router
        per client and per block: agreement, usefulness,
        redundancy, stability  ->  mask m between 0 and 1
                     /                        \
        shared part  m · Δ_i          erasable part  (1 - m) · Δ_i
                |                               |
                v                               v
      θ_s  +=  Σ w_i · m · Δ_i          E_i  +=  w_i · (1 - m) · Δ_i
                \                               /
                 +--------->  next round  <-----+
```

`w_i` is client `i`'s share of the training data. The router never invents new
knowledge: for every block, shared part + erasable part = the original update.

## Lifecycle

```text
Phase I   Train with the router      ->  θ_s and one E_i per client
Phase II  Forget client f            ->  θ_eff without E_f   (no training)
Verify    Compare with retraining    ->  accuracy, prediction distance,
          without client f               membership inference, time
```

`main.py` runs all three phases in one command. `unlearn_saved.py` runs
Phase II later from saved files (see [Unlearning](07-unlearning.md)).

## What the router looks at

Each client update is cut into a few **blocks** (with the default MLP, one per
linear layer). For every client and block the router computes four scores in
`[0, 1]`:

| Score | Question it answers |
|-------|---------------------|
| Agreement | Do other clients push this block in the same direction? |
| Usefulness | Does this block reduce the loss on a small server-held reference set? |
| Redundancy | Could the other clients reproduce this block's direction without client `i`? |
| Stability (LOCS) | Does the shared model change much if client `i`'s shared part is left out? |

High scores mean the knowledge is broadly supported, so it goes to `θ_s`. Low
scores mean it is specific to one client, so it goes to that client's `E_i`.
Details and formulas: [Knowledge Router](06-router.md).

## LOCS has two roles

*Leave-One-Client Stability* (LOCS) is used twice:

1. As a **gate** in the routing score, so unstable knowledge is kept erasable.
2. As a **training objective** on the server, `L_total = L_task + λ_s · L_LOCS`
   (paper default `λ_s = 0.1`), whose gradient reaches `θ_s`.

## Next

Run something: [Getting started](02-getting-started.md).
See how the code is organized: [Architecture](03-architecture.md).
