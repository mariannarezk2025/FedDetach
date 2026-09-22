"""Usefulness score (Sec. 4.2.2, Eqs. 11–13).

Conceptual (exact) definition, kept ONLY for calibration / validation:

    u_{i,k} = L(θ_eff^t; D_ref)
              − L(θ_eff^t + η Δ_{i,k}^t; D_ref)              # Eq. 11

Operational implementation (used for routing every round): compute the
reference gradient ONCE per round,

    g_ref^t = ∇_θ L(θ_eff^t; D_ref)

then estimate each block's usefulness with a single inner product,

    û_{i,k} = −η g_{ref,k}^⊤ Δ_{i,k}                          # Eq. 12
    U_{i,k} = σ(γ_u û_{i,k})                                  # Eq. 13

No temporary model is built per client-block pair.
"""
from __future__ import annotations

import copy
from typing import Dict

import torch
import torch.nn as nn

StateDict = Dict[str, torch.Tensor]


def reference_gradient(
    model: nn.Module, theta_eff: StateDict, X_ref: torch.Tensor, y_ref: torch.Tensor
) -> StateDict:
    """Reference gradient used by the Eq. 12 first-order estimator."""
    m = copy.deepcopy(model)
    m.load_state_dict(theta_eff)
    m.train()
    m.zero_grad()
    loss = nn.CrossEntropyLoss()(m(X_ref), y_ref)
    loss.backward()
    return {n: p.grad.detach().clone() for n, p in m.named_parameters()}


def first_order_usefulness(
    g_ref_block: torch.Tensor, delta_block: torch.Tensor, eta: float
) -> float:
    """Eq. 12 — û_{i,k} = −η (g_{ref,k}^t)^⊤ Δ_{i,k}^t."""
    return float(-eta * torch.dot(g_ref_block, delta_block))


def normalize_usefulness(u_raw: float, gamma_u: float) -> float:
    """Eq. 13 — U_{i,k} = σ(γ_u û_{i,k}) ∈ [0, 1]."""
    return float(torch.sigmoid(torch.tensor(gamma_u * u_raw)))


# ---------------------------------------------------------------------------
# Exact usefulness — validation/calibration ONLY (Sec. 13: "reserved for
# calibration or experimental comparison"). Never called in the routing loop.
# ---------------------------------------------------------------------------
@torch.no_grad()
def exact_usefulness(
    model: nn.Module,
    theta_eff: StateDict,
    delta_block_state: StateDict,
    X_ref: torch.Tensor,
    y_ref: torch.Tensor,
    eta: float,
) -> float:
    """Eq. 11 — exact raw usefulness u_{i,k} = L_before − L_after."""
    loss_fn = nn.CrossEntropyLoss()
    m = copy.deepcopy(model)
    m.load_state_dict(theta_eff)
    m.eval()
    l_before = float(loss_fn(m(X_ref), y_ref))
    cand = {n: theta_eff[n] + eta * delta_block_state.get(n, torch.zeros_like(theta_eff[n]))
            for n in theta_eff}
    m.load_state_dict(cand)
    l_after = float(loss_fn(m(X_ref), y_ref))
    return l_before - l_after                            # Eq. 11
