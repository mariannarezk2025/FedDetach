"""Leave-One-Client Stability — LOCS (Sec. 4.2.4, Eqs. 17–22).

Shared knowledge should satisfy h_s^all(x) ≈ h_s^{-i}(x) for every client:
the shared representation should remain approximately unchanged when any
one client's candidate shared contribution is removed.

Pipeline for an audited client C_i:
  1. shared candidate with all clients (initial masks m^0):
         G_{s,k}^all = Σ_j w_j m_{j,k}^0 Δ_{j,k}
         θ_s^all     = θ_s^t + η G_s^all                     # Eq. 17
  2. leave-one-client candidate:
         G_{s,k}^{-i} = Σ_{j≠i} w_j m_{j,k}^0 Δ_{j,k} / Σ_{j≠i} w_j
         θ_s^{-i}     = θ_s^t + η G_s^{-i}                   # Eq. 18
  3. normalized representation distance on D_ref:
         d_{i,k}^LOO = (1/|D_ref|) Σ_x ||h_{s,k}(x;θ^all) − h_{s,k}(x;θ^{-i})||²
                       / (||h_{s,k}(x;θ^all)||² + ε)          # Eq. 19
  4. stability score:
         I_{i,k} = exp(−γ_s d_{i,k}^LOO)                     # Eq. 20

h_{s,k} is the representation produced by the module associated with
block k (captured with forward hooks). For block schemes without an
aligned module (chunk), the model output (logits) is used as the
representation, the simplest model-agnostic fallback for that scheme.

The expensive measurement is evaluated only for the Eq. 24 audit set.
"""
from __future__ import annotations

import copy
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
from torch.func import functional_call

from federated.block_partition import BlockPartitioner

StateDict = Dict[str, torch.Tensor]


def shared_candidate_all(
    theta_s: StateDict,
    masked_updates: Dict[int, StateDict],
    weights: Dict[int, float],
    eta: float,
) -> StateDict:
    """Eq. 17 — θ_s^all = θ_s^t + η Σ_j w_j m_{j}^0 ⊙ Δ_j."""
    out = {n: v.clone() for n, v in theta_s.items()}
    for j, upd in masked_updates.items():
        for n in out:
            out[n] += eta * weights[j] * upd[n]
    return out


def shared_candidate_without(
    theta_s: StateDict,
    masked_updates: Dict[int, StateDict],
    weights: Dict[int, float],
    exclude: int,
    eta: float,
) -> StateDict:
    """Eq. 18 — leave-one-client shared candidate (renormalized weights)."""
    out = {n: v.clone() for n, v in theta_s.items()}
    den = sum(w for j, w in weights.items() if j != exclude)
    if den <= 0:
        return out
    for j, upd in masked_updates.items():
        if j == exclude:
            continue
        for n in out:
            out[n] += eta * (weights[j] / den) * upd[n]
    return out


class RepresentationProbe:
    """Runs a model on D_ref and captures per-block representations."""

    def __init__(self, model: nn.Module, partitioner: BlockPartitioner):
        self.model_template = model
        self.partitioner = partitioner

    @torch.no_grad()
    def block_representations(
        self, theta: StateDict, X_ref: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        m = copy.deepcopy(self.model_template)
        m.load_state_dict(theta)
        m.eval()
        captured: Dict[str, torch.Tensor] = {}
        hooks = []
        module_map = dict(m.named_modules())
        wanted = set(v for v in self.partitioner.block_module.values() if v)
        for mname in wanted:
            mod = module_map[mname]
            hooks.append(
                mod.register_forward_hook(
                    lambda _mod, _inp, out, key=mname: captured.__setitem__(key, out.detach())
                )
            )
        logits = m(X_ref)
        for h in hooks:
            h.remove()
        reps: Dict[str, torch.Tensor] = {}
        for bid, mname in self.partitioner.block_module.items():
            reps[bid] = captured[mname] if mname else logits.detach()
        return reps

    def differentiable_block_representations(
        self, theta: StateDict, X_ref: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """Capture block representations without severing autograd.

        ``load_state_dict`` copies values into module parameters and therefore
        cannot connect a candidate state back to ``theta_s``.  A stateless
        functional call substitutes the candidate tensors for the forward
        pass, while non-detaching hooks retain that connection.
        """
        m = copy.deepcopy(self.model_template)
        m.eval()
        captured: Dict[str, torch.Tensor] = {}
        hooks = []
        module_map = dict(m.named_modules())
        wanted = set(v for v in self.partitioner.block_module.values() if v)
        for mname in wanted:
            mod = module_map[mname]
            hooks.append(
                mod.register_forward_hook(
                    lambda _mod, _inp, out, key=mname: captured.__setitem__(key, out)
                )
            )
        try:
            logits = functional_call(m, theta, (X_ref,))
        finally:
            for hook in hooks:
                hook.remove()
        reps: Dict[str, torch.Tensor] = {}
        for bid, mname in self.partitioner.block_module.items():
            reps[bid] = captured[mname] if mname else logits
        return reps


def loo_distance_tensor(
    h_all: torch.Tensor, h_wo: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    """Differentiable Eq. 19 normalized representation distance."""
    num = (h_all - h_wo).pow(2).sum(dim=1)
    den = h_all.pow(2).sum(dim=1) + eps
    return (num / den).mean()


def loo_distance(h_all: torch.Tensor, h_wo: torch.Tensor, eps: float = 1e-8) -> float:
    """Float-valued Eq. 19 used by the routing/cache path."""
    return float(loo_distance_tensor(h_all, h_wo, eps).detach())


def stability_score(d_loo: float, gamma_s: float) -> float:
    """Eq. 20 — I_{i,k} = exp(−γ_s d_{i,k}^LOO) ∈ (0, 1]."""
    return float(torch.exp(torch.tensor(-gamma_s * d_loo)))


def locs_for_client(
    probe: RepresentationProbe,
    theta_all: StateDict,
    theta_without_i: StateDict,
    X_ref: torch.Tensor,
    block_ids: List[str],
    gamma_s: float,
    eps: float = 1e-8,
) -> Dict[str, Dict[str, float]]:
    """Compute d^LOO (Eq. 19) and I (Eq. 20) for every block of one client."""
    reps_all = probe.block_representations(theta_all, X_ref)
    reps_wo = probe.block_representations(theta_without_i, X_ref)
    out: Dict[str, Dict[str, float]] = {}
    for bid in block_ids:
        h_all = reps_all[bid].flatten(1)
        h_wo = reps_wo[bid].flatten(1)
        d = loo_distance(h_all, h_wo, eps)          # Eq. 19
        out[bid] = {"d_loo": d, "I": stability_score(d, gamma_s)}  # Eq. 20
    return out


def differentiable_locs_loss(
    probe: RepresentationProbe,
    theta_s: StateDict,
    masked_updates: Dict[int, StateDict],
    weights: Dict[int, float],
    audited_pairs: Sequence[Tuple[int, str]],
    X_ref: torch.Tensor,
    eta: float,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Eq. 22 over the exact audited pairs, retaining a path to ``theta_s``.

    Client updates and masks are fixed routing outputs.  Only the shared base
    state is optimized here; the all-client and leave-one-client candidates
    remain exactly those of Eqs. 17–18.
    """
    audited = set(audited_pairs)
    if not audited:
        # A graph-connected scalar makes the no-audit case well-defined while
        # producing an exact zero gradient.
        return sum(
            (value.reshape(-1)[0] * 0.0)
            for value in theta_s.values()
            if value.is_floating_point()
        )

    theta_all = shared_candidate_all(theta_s, masked_updates, weights, eta)
    reps_all = probe.differentiable_block_representations(theta_all, X_ref)
    distances: List[torch.Tensor] = []
    for client_id in sorted({client_id for client_id, _ in audited}):
        theta_without = shared_candidate_without(
            theta_s, masked_updates, weights, client_id, eta
        )
        reps_without = probe.differentiable_block_representations(
            theta_without, X_ref
        )
        for block_id in probe.partitioner.block_ids:
            if (client_id, block_id) not in audited:
                continue
            h_all = reps_all[block_id].flatten(1)
            h_without = reps_without[block_id].flatten(1)
            distances.append(loo_distance_tensor(h_all, h_without, eps))
    return torch.stack(distances).mean()
