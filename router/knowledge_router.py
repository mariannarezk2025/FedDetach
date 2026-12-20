"""Knowledge Router (Sections 4–6) — per-round orchestration.

Per communication round (Algorithm 1):
  1. Agreement A_{i,k} for every pair                  — Eqs. 8–10
  2. Reference-gradient usefulness U for every pair    — Eqs. 11–13
  3. Provisional score from cached R and I              — Eq. 23
     Audit set = scheduled union uncertain pairs        — Eq. 24
  4. Refresh redundancy R for audited pairs             — Eqs. 14–16
  5. Initial sharedness S (Eq. 25); preliminary mask m^0 = σ(κ(S~ − τ))
     from the provisional score                       — Algorithm 1, line 6
  6. Refresh LOCS I for audited pairs                    — Eqs. 17–20
  7. Apply the LOCS gate and final mask                  — Eqs. 26–27
  8. Split every block into shared and erasable parts   — Eq. 28

Cache note: caches are initialized to 1.0, but round t=0 satisfies
``t mod T_R == 0`` (Eq. 24), so a full audit populates every cache
before any cached value can influence a real routing decision.

LOCS has both roles from the paper: this module keeps the routing gate from
Eq. 26, and exposes the audited candidates to the server so Eqs. 21–22 can
be optimized without crossing the client-local SGD boundary.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from federated.block_partition import BlockPartitioner
from router.agreement import agreement_score, leave_one_out_mean
from router.locs import (
    RepresentationProbe,
    locs_for_client,
    shared_candidate_all,
    shared_candidate_without,
)
from router.redundancy import redundancy_score, remaining_client_basis
from router.routing_score import (
    audit_due,
    final_mask,
    final_sharedness,
    initial_mask,
    initial_sharedness,
    provisional_score,
    split_block,
)
from router.usefulness import (
    exact_usefulness,
    first_order_usefulness,
    normalize_usefulness,
    reference_gradient,
)

StateDict = Dict[str, torch.Tensor]


@dataclass
class LOCSOptimizationContext:
    """Fixed routing outputs needed by the differentiable Eq. 22 pass."""

    masked_updates: Dict[int, StateDict]
    weights: Dict[int, float]
    audited_pairs: Tuple[Tuple[int, str], ...]
    eta: float
    eps: float


@dataclass
class RoutingRecord:
    round: int
    client_id: int
    block_id: str
    agreement_score: float
    usefulness_score: float
    redundancy_score: float
    locs_score: float
    provisional_sharedness: float
    final_sharedness: float
    routing_mask: float
    routing_decision: str          # "shared" if m >= 0.5 else "erasable"
    redundancy_refreshed: bool
    locs_refreshed: bool
    exact_usefulness_score: Optional[float] = None
    usefulness_approximation_error: Optional[float] = None


ABLATIONS = ("none", "no_redundancy", "no_locs", "random")


@dataclass
class KnowledgeRouter:
    cfg: dict
    partitioner: BlockPartitioner
    model_template: nn.Module
    # caches: (client_id, block_id) -> most recent value (Sec. 4.4)
    R_cache: Dict[Tuple[int, str], float] = field(default_factory=dict)
    I_cache: Dict[Tuple[int, str], float] = field(default_factory=dict)
    last_locs_context: Optional[LOCSOptimizationContext] = field(
        default=None, init=False, repr=False
    )
    # Random-routing ablation draws its masks from this generator.
    _ablation_rng: Optional[random.Random] = field(default=None, init=False, repr=False)

    def route(
        self,
        t: int,
        theta_eff: StateDict,
        theta_s: StateDict,
        deltas: Dict[int, StateDict],
        weights: Dict[int, float],
        X_ref: torch.Tensor,
        y_ref: torch.Tensor,
    ):
        """Returns (shared_blocks, erasable_blocks, records, locs_penalty)."""
        r = self.cfg["router"]
        alpha, tau, delta_u = r["alpha"], r["tau"], r["delta"]
        kappa, eta, eps = r["kappa"], r["eta"], r["epsilon"]
        gamma_u, gamma_s, T_R = r["gamma_u"], r["gamma_s"], r["T_R"]
        # Component ablations (not the paper method). Agreement and usefulness
        # are ablated through alpha (1 and 0); these cover the remaining parts.
        ablation = r.get("ablation", "none")
        if ablation not in ABLATIONS:
            raise ValueError(f"router.ablation must be one of {ABLATIONS}, got {ablation!r}")
        if ablation == "random" and self._ablation_rng is None:
            self._ablation_rng = random.Random(self.cfg.get("training_seed", self.cfg["seed"]))

        clients = sorted(deltas.keys())
        block_ids = self.partitioner.block_ids

        # Partition every client update into K blocks (Eq. 7)
        blocks: Dict[int, Dict[str, torch.Tensor]] = {
            i: self.partitioner.split(deltas[i]) for i in clients
        }

        # ---- 1. Agreement (Eqs. 8–10) — every round ---------------------
        A: Dict[Tuple[int, str], float] = {}
        for k in block_ids:
            per_client = {i: blocks[i][k] for i in clients}
            for i in clients:
                loo = leave_one_out_mean(per_client, weights, exclude=i)   # Eq. 8
                A[(i, k)] = agreement_score(blocks[i][k], loo, eps)        # Eqs. 9–10

        # ---- 2. Usefulness (Eqs. 11–13) — every round -------------------
        g_ref = reference_gradient(self.model_template, theta_eff, X_ref, y_ref)
        g_blocks = self.partitioner.split(
            {n: g_ref.get(n, torch.zeros_like(v)) for n, v in theta_eff.items()}
        )
        U: Dict[Tuple[int, str], float] = {}
        for i in clients:
            for k in block_ids:
                u_raw = first_order_usefulness(g_blocks[k], blocks[i][k], eta)    # Eq. 12
                U[(i, k)] = normalize_usefulness(u_raw, gamma_u)                  # Eq. 13

        # ---- 3. Provisional scores + audit set (Eqs. 23–24) -------------
        S_tilde: Dict[Tuple[int, str], float] = {}
        audit: Dict[Tuple[int, str], bool] = {}
        for i in clients:
            for k in block_ids:
                R_old = self.R_cache.get((i, k), 1.0)
                I_old = self.I_cache.get((i, k), 1.0)
                st = provisional_score(R_old, I_old, A[(i, k)], U[(i, k)], alpha)  # Eq. 23
                S_tilde[(i, k)] = st
                audit[(i, k)] = audit_due(t, T_R, st, tau, delta_u)                # Eq. 24

        # ---- 4. Redundancy refresh for audited pairs (Eqs. 14–16) -------
        # Optional exact-usefulness calibration on the existing audit set.
        # Routing continues to use the first-order score from Eq. 12.
        U_exact: Dict[Tuple[int, str], float] = {}
        if r.get("exact_usefulness_check", False):
            for i in clients:
                for k in block_ids:
                    if not audit[(i, k)]:
                        continue
                    one_block = self.partitioner.merge({k: blocks[i][k]})
                    raw = exact_usefulness(
                        self.model_template, theta_eff, one_block,
                        X_ref, y_ref, eta,
                    )
                    U_exact[(i, k)] = normalize_usefulness(raw, gamma_u)

        R_used: Dict[Tuple[int, str], float] = {}
        for k in block_ids:
            per_client = {i: blocks[i][k] for i in clients}
            audited_here = [i for i in clients if audit[(i, k)]]
            for i in clients:
                if i in audited_here and len(clients) > 1:
                    Q = remaining_client_basis(per_client, exclude=i, eps=eps)  # Eq. 14
                    self.R_cache[(i, k)] = redundancy_score(blocks[i][k], Q, eps)  # Eqs. 15–16
                if ablation == "no_redundancy":
                    self.R_cache[(i, k)] = 1.0
                R_used[(i, k)] = self.R_cache.get((i, k), 1.0)

        # ---- 5. Initial sharedness + masks (Eq. 25 / Algorithm 1) -------
        S0: Dict[Tuple[int, str], float] = {}
        m0: Dict[Tuple[int, str], float] = {}
        for i in clients:
            for k in block_ids:
                S0[(i, k)] = initial_sharedness(R_used[(i, k)], A[(i, k)], U[(i, k)], alpha)  # Eq. 25
                # Algorithm 1, line 6: the preliminary mask comes from the
                # provisional score S~ (cached R and I, Eq. 23), not from S.
                m0[(i, k)] = initial_mask(S_tilde[(i, k)], kappa, tau)

        # ---- 6. LOCS refresh for audited clients (Eqs. 17–20) -----------
        # Initial-mask-weighted updates used by the shared candidates.
        masked_updates: Dict[int, StateDict] = {}
        for i in clients:
            masked_updates[i] = self.partitioner.merge(
                {k: m0[(i, k)] * blocks[i][k] for k in block_ids}
            )
        probe = RepresentationProbe(self.model_template, self.partitioner)
        theta_all = shared_candidate_all(theta_s, masked_updates, weights, eta)  # Eq. 17
        locs_d: List[float] = []
        audited_clients = sorted({i for (i, k), a in audit.items() if a})
        self.last_locs_context = LOCSOptimizationContext(
            masked_updates=masked_updates,
            weights=dict(weights),
            audited_pairs=tuple(sorted(pair for pair, due in audit.items() if due)),
            eta=eta,
            eps=eps,
        )
        for i in audited_clients:
            theta_wo = shared_candidate_without(theta_s, masked_updates, weights, i, eta)  # Eq. 18
            res = locs_for_client(
                probe, theta_all, theta_wo, X_ref, block_ids, gamma_s, eps
            )                                                                    # Eqs. 19–20
            for k in block_ids:
                if audit[(i, k)]:
                    self.I_cache[(i, k)] = 1.0 if ablation == "no_locs" else res[k]["I"]
                    locs_d.append(res[k]["d_loo"])

        # L_LOCS (Eq. 22) over the audited pairs actually evaluated at t.
        locs_penalty = float(sum(locs_d) / len(locs_d)) if locs_d else 0.0

        # ---- 7–8. Final score, mask, split (Eqs. 26–28) -----------------
        shared_blocks: Dict[int, Dict[str, torch.Tensor]] = {i: {} for i in clients}
        erasable_blocks: Dict[int, Dict[str, torch.Tensor]] = {i: {} for i in clients}
        records: List[RoutingRecord] = []
        for i in clients:
            for k in block_ids:
                I_used = self.I_cache.get((i, k), 1.0)
                s_star = final_sharedness(I_used, S0[(i, k)])          # Eq. 26
                m = final_mask(s_star, kappa, tau)                     # Eq. 27
                if ablation == "random":
                    m = 1.0 if self._ablation_rng.random() < float(r["random_shared_prob"]) else 0.0
                sh, er = split_block(blocks[i][k], m)                  # Eq. 28
                shared_blocks[i][k] = sh
                erasable_blocks[i][k] = er
                records.append(
                    RoutingRecord(
                        round=t, client_id=i, block_id=k,
                        agreement_score=A[(i, k)], usefulness_score=U[(i, k)],
                        redundancy_score=R_used[(i, k)], locs_score=I_used,
                        provisional_sharedness=S_tilde[(i, k)],
                        final_sharedness=s_star, routing_mask=m,
                        routing_decision="shared" if m >= 0.5 else "erasable",
                        redundancy_refreshed=audit[(i, k)],
                        locs_refreshed=audit[(i, k)],
                        exact_usefulness_score=U_exact.get((i, k)),
                        usefulness_approximation_error=(
                            abs(U[(i, k)] - U_exact[(i, k)])
                            if (i, k) in U_exact else None
                        ),
                    )
                )
        return shared_blocks, erasable_blocks, records, locs_penalty
