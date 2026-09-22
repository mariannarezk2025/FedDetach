# 13. Glossary

Symbols and terms used across the documentation.

## Models and updates

| Symbol | Name | Meaning |
|--------|------|---------|
| `θ_s` | Shared model | Persistent knowledge supported by several clients |
| `E_i` | Erasable memory | Knowledge attributed to client `i`, stored as block vectors |
| `g_i` | Gate | Multiplier on `E_i`; 1 while active, 0 after deactivation |
| `θ_eff` | Effective model | `θ_s + Σ g_i · E_i`; the model clients train from and the one evaluated |
| `θ_eff^{-i}` | Detached model | `θ_eff` without client `i`'s memory |
| `θ_retrain^{-i}` | Retrained reference | Model trained from scratch without client `i` |
| `Δ_i` | Client update | `θ_i − θ_eff` after local training |
| `Δ_{i,k}` | Block update | Block `k` of `Δ_i` |
| `K` | Number of blocks | How many blocks an update is cut into |
| `w_i` | Client weight | Client `i`'s share of the participating clients' samples |
| `D_ref` | Reference set | Small server-held dataset, disjoint from all clients |

## Router quantities

| Symbol | Name | Range | Meaning |
|--------|------|-------|---------|
| `A` | Agreement | 0 to 1 | Direction match with the other clients |
| `U` | Usefulness | 0 to 1 | Estimated loss reduction on `D_ref` |
| `R` | Redundancy | 0 to 1 | Share of the block reproducible by the other clients |
| `I` | Stability (LOCS score) | above 0 to 1 | Shared-model stability when client `i` is left out |
| `d` | LOCS distance | 0 and up | Normalized change of a layer's output when client `i` is left out |
| `S̃` | Provisional score | 0 to 1 | Score from cached `R` and `I`; decides auditing |
| `S` | Sharedness | 0 to 1 | `R · (α·A + (1−α)·U)` |
| `S*` | Final sharedness | 0 to 1 | `I · S` |
| `m⁰`, `m` | Preliminary and final mask | 0 to 1 | Fraction of a block routed to the shared model |

## Router parameters

| Symbol | Key | Meaning |
|--------|-----|---------|
| `α` | `alpha` | Agreement versus usefulness weight |
| `τ` | `tau` | Sharing threshold |
| `κ` | `kappa` | Mask steepness |
| `η` | `eta` | Step scale |
| `γ_u`, `γ_s` | `gamma_u`, `gamma_s` | Sharpness of usefulness and stability |
| `ε` | `epsilon` | Numerical guard |
| `T_R` | `T_R` | Scheduled audit period |
| `δ` | `delta` | Uncertainty band for extra audits |
| `λ_s` | `lambda_s` | Weight of `L_LOCS` in the server objective |

## Losses

| Symbol | Meaning |
|--------|---------|
| `L_task` | Cross-entropy on the reference set |
| `L_LOCS` | Mean LOCS distance over audited client-block pairs |
| `L_total` | `L_task + λ_s · L_LOCS` |

## Terms

| Term | Meaning |
|------|---------|
| **Audit** | Recomputing the expensive scores (redundancy and stability) for a client-block pair |
| **Block** | One slice of a client update, scored and routed on its own |
| **Cache** | Last computed redundancy or stability value, reused between audits |
| **Client-level unlearning** | Removing one client's influence from a trained model |
| **Deletion-safe checkpoint** | A round whose intact and detached scores meet the configured limits |
| **Dirichlet partition** | Non-IID split using `Dirichlet(β)` class proportions |
| **Forget client** | The client removed in Phase II (`unlearning.forget_client`) |
| **Knowledge Router** | Server component that splits updates into shared and erasable parts |
| **LOCS** | Leave-One-Client Stability |
| **Membership inference** | Attack that tries to tell whether a row was in the training data |
| **Paper profile** | The training and data settings declared in the manuscript |
| **Structural detachment** | Deleting a client's erasable memory and rebuilding `θ_eff` |
