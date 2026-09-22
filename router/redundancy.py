"""Redundancy score (Sec. 4.2.3, Eqs. 14–16).

"If client C_i were absent, could the remaining clients still express
approximately the same knowledge direction contained in block Δ_{i,k}?"

Implementation notes for numerical stability and efficiency:
  * columns are unit-normalized before basis construction (Eq. 14);
  * the orthonormal basis Q_{-i,k} is obtained with a *reduced* QR
    decomposition of the (d × m) column matrix, m = #remaining clients,
    so we never form a d × d projector — the projection in Eq. 15 is
    computed as Q (Qᵀ Δ), two thin matvecs;
  * rank-deficient column sets are handled by dropping near-zero
    R-diagonal directions (truncated basis), which is equivalent to a
    truncated SVD basis for this purpose;
  * near-zero client blocks return R = 0 (nothing to reproduce, and the
    ε in Eq. 16 keeps the ratio finite).

Expensive — refreshed only on the audit schedule (Sec. 4.4).
"""
from __future__ import annotations

from typing import Dict

import torch


def remaining_client_basis(
    blocks: Dict[int, torch.Tensor], exclude: int, eps: float = 1e-8, rank_tol: float = 1e-6
) -> torch.Tensor:
    """Eq. 14 — unit-normalized support matrix M_{-i,k}; then its
    orthonormal column-space basis Q_{-i,k} via reduced QR (Sec. 4.3 Step 3).

    Returns a (d × r) matrix with orthonormal columns (r ≤ #remaining).
    """
    cols = []
    for j, vec in blocks.items():
        if j == exclude:
            continue
        nrm = vec.norm(p=2)
        if nrm > eps:
            cols.append(vec / nrm)  # Eq. 14 — normalize away update magnitude
    if not cols:
        d = blocks[exclude].numel()
        return torch.zeros(d, 0)
    M = torch.stack(cols, dim=1).double()          # d × m, m small (≤ N_t − 1)
    Q, R = torch.linalg.qr(M, mode="reduced")      # thin QR — no d×d matrix
    diag = R.diagonal().abs()
    keep = diag > rank_tol * max(1.0, float(diag.max()))
    return Q[:, keep]                              # truncated orthonormal basis


def redundancy_score(
    delta_ik: torch.Tensor, Q: torch.Tensor, eps: float = 1e-8
) -> float:
    """Eqs. 15–16 — project Δ_{i,k} onto span(Q) and compare energies.

        p_{i,k} = Q Qᵀ Δ_{i,k}                              # Eq. 15
        R_{i,k} = ||p_{i,k}||² / (||Δ_{i,k}||² + ε)          # Eq. 16
    """
    if Q.shape[1] == 0:
        return 0.0
    d = delta_ik.double()
    p = Q @ (Q.T @ d)                              # Eq. 15 — thin projection
    r = float(p.pow(2).sum() / (d.pow(2).sum() + eps))   # Eq. 16
    return min(max(r, 0.0), 1.0)                   # projection energy ≤ 1
