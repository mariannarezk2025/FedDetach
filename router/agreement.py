"""Agreement score (Sec. 4.2.1, Eqs. 8–10).

"Is this block moving in approximately the same direction as the
corresponding blocks learned by the other clients?"

Cheap (vector ops on already-received updates) — computed every round.
"""
from __future__ import annotations

from typing import Dict

import torch


def leave_one_out_mean(
    blocks: Dict[int, torch.Tensor], weights: Dict[int, float], exclude: int
) -> torch.Tensor:
    """Eq. 8 — weighted mean update of the other participating clients:

        Δ_{-i,k}^t = Σ_{j≠i} w_j Δ_{j,k}^t / Σ_{j≠i} w_j
    """
    num = None
    den = 0.0
    for j, vec in blocks.items():
        if j == exclude:
            continue
        num = weights[j] * vec if num is None else num + weights[j] * vec
        den += weights[j]
    if num is None or den == 0.0:
        return torch.zeros_like(blocks[exclude])
    return num / den


def agreement_score(
    delta_ik: torch.Tensor, delta_others_mean: torch.Tensor, eps: float = 1e-8
) -> float:
    """Eq. 9 — raw cosine agreement; Eq. 10 — map to [0, 1].

        A_raw = <Δ_{i,k}, Δ_{-i,k}> / (||Δ_{i,k}|| ||Δ_{-i,k}|| + ε)   # Eq. 9
        A     = (A_raw + 1) / 2                                        # Eq. 10
    """
    denom = delta_ik.norm(p=2) * delta_others_mean.norm(p=2) + eps
    a_raw = torch.dot(delta_ik, delta_others_mean) / denom
    a = (a_raw + 1.0) / 2.0                       # Eq. 10 — normalize to [0,1]
    return float(a.clamp(0.0, 1.0))
