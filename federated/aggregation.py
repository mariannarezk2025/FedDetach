"""Aggregation rules.

Standard FedAvg is kept as a separate code path so experiments can
cleanly compare:
  * standard aggregation (baseline / retraining gold standard), and
  * the proposed Knowledge-Router shared aggregation (Eq. 29).
"""
from __future__ import annotations

from typing import Dict

import torch

StateDict = Dict[str, torch.Tensor]


def client_weights(n_samples: Dict[int, int]) -> Dict[int, float]:
    """Data-proportional weights w_j = n_j / Σ_q n_q."""
    total = sum(n_samples.values())
    return {i: n / total for i, n in n_samples.items()}


def fedavg(theta: StateDict, deltas: Dict[int, StateDict], weights: Dict[int, float]) -> StateDict:
    """Standard FedAvg baseline: θ^{t+1} = θ^t + Σ_i w_i Δ_i (no routing)."""
    out = {n: v.clone() for n, v in theta.items()}
    for i, d in deltas.items():
        for n in out:
            out[n] += weights[i] * d[n]
    return out


def router_shared_update(
    theta_s: StateDict, shared_deltas: Dict[int, StateDict], weights: Dict[int, float]
) -> StateDict:
    """Eq. 29 — θ_s^{t+1} = θ_s^t + Σ_{i∈C_t} w_i Δ_i^shared."""
    out = {n: v.clone() for n, v in theta_s.items()}
    for i, d in shared_deltas.items():
        for n in out:
            out[n] += weights[i] * d[n]
    return out
