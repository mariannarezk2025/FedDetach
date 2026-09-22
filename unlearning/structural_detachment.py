"""Structural client unlearning (Sec. 9, Eq. 34–36).

On a valid forget request from C_i the server:
  1. locates E_i (Sec. 9.1) — no new redundancy analysis is run;
  2. detaches it:  E_i → ∅ (Eq. 34)  or  g_i = 0 (Eq. 35);
  3. rebuilds the effective model:

        θ_eff^{-i} = θ_s + Σ_{j≠i} E_j        # Eq. 36

There is NO gradient ascent, NO retraining, NO secondary redundancy
decomposition and NO distillation here (task spec §10) — training
already decided what is attributable; unlearning only executes that
decision.
"""
from __future__ import annotations

import time
from typing import Dict, Tuple

import torch

from unlearning.erasable_memory import ErasableMemory

StateDict = Dict[str, torch.Tensor]


def effective_model(theta_s: StateDict, memory: ErasableMemory) -> StateDict:
    """Eq. 30 / Eq. 36 — θ_eff = θ_s + Σ_i g_i E_i."""
    out = {n: v.clone() for n, v in theta_s.items()}
    residual_sum = memory.sum_active()
    for n in out:
        if n in residual_sum:
            out[n] += residual_sum[n]
    return out


def preview_detach(
    theta_s: StateDict,
    memory: ErasableMemory,
    client_id: int,
) -> StateDict:
    """Build ``theta_eff^{-i}`` without changing erasable memory.

    Training-time checkpoint validation uses this read-only form of Eq. 36.
    The actual forget operation remains :func:`structural_detach`.
    """
    out = effective_model(theta_s, memory)
    client_residual = memory.state_dict_of(client_id)
    for name, value in client_residual.items():
        out[name] -= value
    return out


def structural_detach(
    theta_s: StateDict,
    memory: ErasableMemory,
    client_id: int,
    mode: str = "delete",
) -> Tuple[StateDict, float]:
    """Perform the forget request for ``client_id``.

    mode="delete"     → Eq. 34 — E_i → ∅
    mode="deactivate" → Eq. 35 — g_i = 0

    Returns (θ_eff^{-i}, wall_clock_seconds). The unlearning cost is the
    cost of this function alone (task spec §14: unlearning execution time).
    """
    t0 = time.perf_counter()
    if mode == "delete":
        memory.delete(client_id)          # Eq. 34
    elif mode == "deactivate":
        memory.deactivate(client_id)      # Eq. 35
    else:
        raise KeyError(f"Unknown detachment mode '{mode}'")
    theta_unlearned = effective_model(theta_s, memory)   # Eq. 36
    return theta_unlearned, time.perf_counter() - t0
