# 6. Knowledge Router

**In one sentence:** for every client and every block, the router computes four
scores, combines them into a mask between 0 and 1, and uses the mask to split
the update into a shared part and an erasable part.

| Component | File |
|-----------|------|
| Round orchestration and routing records | `router/knowledge_router.py` |
| Agreement | `router/agreement.py` |
| Usefulness | `router/usefulness.py` |
| Redundancy | `router/redundancy.py` |
| Stability (LOCS) | `router/locs.py` |
| Scores, masks, audit schedule, split | `router/routing_score.py` |

## Inputs and outputs

`KnowledgeRouter.route` receives, once per round:

- the effective model `θ_eff` and shared model `θ_s`,
- each participating client's update `Δ_i` and weight `w_i`,
- the reference set (`X_ref`, `y_ref`).

It returns the shared blocks, the erasable blocks, one `RoutingRecord` per
client-block pair, and the mean LOCS penalty of the round. It also keeps
`last_locs_context` (the fixed masked updates and the audited pairs) so the
server can build the differentiable LOCS objective
([Training](05-training.md#server-objective-step)).

## The four signals

All scores lie in `[0, 1]` (LOCS in `(0, 1]`). Higher means "more safely shared".

| Signal | Plain meaning | How it is computed | Cost |
|--------|---------------|--------------------|------|
| **Agreement** `A` (Eqs. 8–10) | Do the other clients move this block the same way? | Cosine between the client's block and the weighted mean of the other clients' blocks, mapped from `[-1, 1]` to `[0, 1]`. | Cheap, every round |
| **Usefulness** `U` (Eqs. 11–13) | Does this block lower the loss on the reference set? | First-order estimate `û = −η · g_ref · Δ`, where `g_ref` is the reference-set gradient at `θ_eff` (computed once per round); then `U = sigmoid(γ_u · û)`. | Cheap, every round |
| **Redundancy** `R` (Eqs. 14–16) | Could the other clients reproduce this direction without client `i`? | Normalize the other clients' blocks, build an orthonormal basis `Q` with a thin QR decomposition, and measure the share of the block's energy inside `span(Q)`: `R = ‖QQᵀΔ‖² / (‖Δ‖² + ε)`. | Expensive, audited pairs only |
| **Stability** `I` (Eqs. 17–20) | Does the shared model change much if client `i`'s shared part is left out? | Build the shared model with all clients (Eq. 17) and without client `i` (Eq. 18). Measure the normalized squared change of the block's layer output over the reference set, `d`; then `I = exp(−γ_s · d)`. | Expensive, audited clients only |

Redundancy and stability are refreshed only on the audit schedule below; the
last computed values are reused in between (the *caches*).

## From scores to a mask

Per round, in this order (Algorithm 1):

1. **Provisional score.** `S̃ = R_cache · I_cache · (α·A + (1−α)·U)` (Eq. 23),
   using cached `R` and `I`.
2. **Audit set.** A pair is audited if `t mod T_R = 0` or `|S̃ − τ| < δ`
   (Eq. 24). Round 0 therefore audits everything and fills the caches.
3. **Refresh redundancy** for audited pairs.
4. **Sharedness.** `S = R · (α·A + (1−α)·U)` (Eq. 25); preliminary mask
   `m⁰ = sigmoid(κ·(S̃ − τ))`, from the provisional score (Algorithm 1, line 6).
5. **Refresh stability** for audited clients, using the `m⁰`-weighted updates.
6. **Final score and mask.** `S* = I · S` (Eq. 26); `m = sigmoid(κ·(S* − τ))`
   (Eq. 27).
7. **Split.** `shared = m · Δ`, `erasable = (1 − m) · Δ` (Eq. 28).

Redundancy and stability act as **gates**: they multiply the score, so a block
that is unique to one client (low `R`) or that destabilizes the shared model
(low `I`) ends up mostly erasable. The routing log labels a pair `shared` when
`m ≥ 0.5`, otherwise `erasable`. This label is for reporting; the actual split
is the smooth `m`.

The **LOCS penalty** of a round is the mean leave-one-out distance `d` over the
audited pairs.

## Parameters

| Key (`router.`) | Paper value | Role |
|-----------------|-------------|------|
| `alpha` | 0.5 | Weight of agreement versus usefulness |
| `tau` | 0.15 | Score threshold for sharing |
| `kappa` | 12 | Steepness of the mask sigmoid |
| `eta` | 1 | Step scale in usefulness and in the LOCS candidate models |
| `gamma_u` | 50 | Sharpness of the usefulness sigmoid |
| `gamma_s` | 10 | Sharpness of the stability score |
| `epsilon` | 1e-8 | Numerical guard |
| `T_R` | 5 | Scheduled audit period (rounds) |
| `delta` | 0.05 | Width of the uncertainty band that triggers extra audits |
| `lambda_s` | 0.1 | Weight of `L_LOCS` in the server objective |
| `exact_usefulness_check` | false | Also compute exact usefulness (Eq. 11) on audited pairs for calibration; routing still uses the first-order score |

## Routing records

Each record has the round, client, block, the four scores, the provisional and
final sharedness, the mask, the decision, whether the pair was audited, and the
optional exact-usefulness fields. The full column list is in
[Outputs](11-outputs.md#routing_logcsv).

`shared_ratio` and `erasable_ratio` in the results are the fractions of
records with each decision. `audit_rate` is the fraction of records whose
redundancy and stability were refreshed.
