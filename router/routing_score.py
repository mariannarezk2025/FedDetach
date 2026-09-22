"""Sharedness scores, routing masks, and the selective-audit schedule.

The current paper numbers the provisional score and audit set as
Eqs. 23–24, the sharedness and LOCS gate as Eqs. 25–26, the final mask as
Eq. 27, and the lossless shared/erasable split as Eq. 28.  The preliminary
mask is part of Algorithm 1 but is not separately numbered.
"""
from __future__ import annotations

import torch


def sigmoid(x: float) -> float:
    return float(torch.sigmoid(torch.tensor(float(x))))


# ---------------------------------------------------------------- schedule
def provisional_score(R_old: float, I_old: float, A: float, U: float, alpha: float) -> float:
    """Eq. 23 — provisional score using cached redundancy and LOCS values."""
    return R_old * I_old * (alpha * A + (1.0 - alpha) * U)


def is_uncertain(S_tilde: float, tau: float, delta: float) -> bool:
    """Return whether a pair lies in the Eq. 24 uncertainty band."""
    return abs(S_tilde - tau) < delta


def audit_due(t: int, T_R: int, S_tilde: float, tau: float, delta: float) -> bool:
    """Eq. 24 — audit scheduled rounds and uncertain client-block pairs."""
    return (t % T_R == 0) or is_uncertain(S_tilde, tau, delta)


# ---------------------------------------------------------------- scores
def initial_sharedness(R: float, A: float, U: float, alpha: float) -> float:
    """Eq. 25 — S = R · [α A + (1−α) U]; redundancy is a gate."""
    return R * (alpha * A + (1.0 - alpha) * U)


def initial_mask(S: float, kappa: float, tau: float) -> float:
    """Algorithm 1 preliminary mask: m^0 = σ(κ (S − τ))."""
    return sigmoid(kappa * (S - tau))


def final_sharedness(I: float, S: float) -> float:
    """Eq. 26 — S* = I · S (LOCS gates the sharedness)."""
    return I * S


def final_mask(S_star: float, kappa: float, tau: float) -> float:
    """Eq. 27 — m = σ(κ (S* − τ))."""
    return sigmoid(kappa * (S_star - tau))


# ---------------------------------------------------------------- split
def split_block(delta_block: torch.Tensor, m: float):
    """Eq. 28 — Δ^shared = m Δ and Δ^erase = (1−m) Δ.

    The identity Δ^shared + Δ^erase = Δ holds exactly by
    construction — the router never invents a new contribution, it only
    decides where the contribution is stored.
    """
    shared = m * delta_block
    erase = (1.0 - m) * delta_block
    return shared, erase
