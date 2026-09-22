"""Federated server (Sec. 11, training phase).

Round loop:
  broadcast θ_eff^t → collect Δ_i^t (Eq. 2) → Knowledge Router
  (Eq. 7–28) → θ_s^{t+1} = θ_s^t + Σ w_i Δ_i^shared (Eq. 29)
  → E_i^{t+1} = E_i^t + w_i Δ_i^erase (Eq. 30)
  → θ_eff^{t+1} = θ_s^{t+1} + Σ_i E_i^{t+1} (Eq. 31).

Also runs the SEPARATE standard-FedAvg path when routing is disabled,
so baseline vs proposed aggregation are directly comparable.
"""
from __future__ import annotations

import csv
import copy
import dataclasses
import os
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call

from evaluation.metrics import CostTracker, classification_report
from federated.aggregation import client_weights, fedavg, router_shared_update
from federated.block_partition import BlockPartitioner
from federated.client import FederatedClient
from router.knowledge_router import KnowledgeRouter, RoutingRecord
from router.locs import RepresentationProbe, differentiable_locs_loss
from unlearning.erasable_memory import ErasableMemory
from unlearning.structural_detachment import effective_model, preview_detach

StateDict = Dict[str, torch.Tensor]

ROUND_LOG_FIELDS = [
    "round", "client_id", "block_id", "agreement_score", "usefulness_score",
    "redundancy_score", "locs_score", "provisional_sharedness",
    "final_sharedness", "routing_mask", "routing_decision",
    "redundancy_refreshed", "locs_refreshed",
    "exact_usefulness_score", "usefulness_approximation_error",
]


def deletion_candidate_better(
    candidate: Dict[str, float],
    incumbent: Optional[Dict[str, float]],
    min_delta: float,
) -> bool:
    """Lexicographic safety-aware checkpoint comparison.

    A checkpoint satisfying the configured pre/post quality and maximum-drop
    constraints always outranks an unsafe checkpoint. Within the same safety
    class, worst-client post-deletion quality is primary and intact quality is
    the tie-breaker.
    """
    if incumbent is None:
        return True
    candidate_safe = bool(candidate["safe"])
    incumbent_safe = bool(incumbent["safe"])
    if candidate_safe != incumbent_safe:
        return candidate_safe
    deletion_gain = candidate["deletion_score"] - incumbent["deletion_score"]
    if deletion_gain > min_delta:
        return True
    if abs(deletion_gain) <= min_delta:
        return candidate["pre_score"] > incumbent["pre_score"] + min_delta
    return False


class FederatedServer:
    def __init__(
        self,
        cfg: dict,
        model: nn.Module,
        clients: List[FederatedClient],
        X_ref: torch.Tensor,
        y_ref: torch.Tensor,
        use_router: bool = True,
        log_path: Optional[str] = None,
    ):
        self.cfg = cfg
        self.model = model
        self.clients = clients
        self.X_ref, self.y_ref = X_ref, y_ref
        self.use_router = use_router

        self.partitioner = BlockPartitioner(
            model, cfg["blocks"]["scheme"], cfg["blocks"]["n_groups"]
        )
        # θ_s^0 initialized from the model; E_i^0 = 0 (Sec. 11)
        self.theta_s: StateDict = {n: v.clone() for n, v in model.state_dict().items()}
        self.memory = ErasableMemory(self.partitioner)
        self.router = KnowledgeRouter(cfg, self.partitioner, model)
        self.costs = CostTracker()
        self.locs_penalties: List[float] = []
        self.weighted_locs_penalties: List[float] = []
        self.task_losses: List[float] = []
        self.total_losses: List[float] = []
        self.locs_gradient_norms: List[float] = []
        self.round_training_history: List[Dict[str, float]] = []
        self.routing_records: List[RoutingRecord] = []
        self.best_round: Optional[int] = None
        self.best_validation_score: Optional[float] = None
        self.best_deletion_validation_score: Optional[float] = None
        self.best_deletion_validation_drop: Optional[float] = None
        self.best_deletion_safe: Optional[bool] = None
        self.best_deletion_client: Optional[int] = None
        self.deletion_validation_history: List[Dict[str, object]] = []
        self.rounds_executed = 0

        self.log_path = log_path
        if log_path:
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            with open(log_path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=ROUND_LOG_FIELDS).writeheader()

    # ------------------------------------------------------------------
    @property
    def theta_eff(self) -> StateDict:
        """Eq. 31 — θ_eff = θ_s + Σ_i g_i E_i."""
        return effective_model(self.theta_s, self.memory)

    # ------------------------------------------------------------------
    def _append_log(self, records: List[RoutingRecord]) -> None:
        if not self.log_path:
            return
        with open(self.log_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=ROUND_LOG_FIELDS)
            for r in records:
                w.writerow(dataclasses.asdict(r))

    def _rewrite_log(self) -> None:
        """Make the CSV consistent with a restored best routed state."""
        if not self.log_path:
            return
        with open(self.log_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=ROUND_LOG_FIELDS)
            w.writeheader()
            for record in self.routing_records:
                w.writerow(dataclasses.asdict(record))

    def _task_loss_tensor(self, theta: StateDict) -> torch.Tensor:
        """Mean reference-set task loss used in the server Eq. 21 step."""
        objective_model = copy.deepcopy(self.model)
        objective_model.eval()
        logits = functional_call(objective_model, theta, (self.X_ref,))
        fed = self.cfg["federation"]
        configured_weights = fed.get("resolved_class_weights")
        class_weights = (
            torch.tensor(
                configured_weights, dtype=logits.dtype, device=logits.device
            )
            if configured_weights is not None else None
        )
        return F.cross_entropy(
            logits,
            self.y_ref,
            weight=class_weights,
            label_smoothing=float(fed.get("label_smoothing", 0.0)),
        )

    @staticmethod
    def _round_routing_summary(records: List[RoutingRecord]) -> Dict[str, float]:
        if not records:
            return {
                "agreement_score_mean": 0.0,
                "usefulness_score_mean": 0.0,
                "redundancy_score_mean": 0.0,
                "locs_stability_mean": 0.0,
                "shared_ratio": 0.0,
                "erasable_ratio": 0.0,
                "audit_rate": 0.0,
            }
        n = len(records)
        shared = sum(record.routing_decision == "shared" for record in records)
        audited = sum(
            record.redundancy_refreshed or record.locs_refreshed
            for record in records
        )
        return {
            "agreement_score_mean": float(np.mean([
                record.agreement_score for record in records
            ])),
            "usefulness_score_mean": float(np.mean([
                record.usefulness_score for record in records
            ])),
            "redundancy_score_mean": float(np.mean([
                record.redundancy_score for record in records
            ])),
            "locs_stability_mean": float(np.mean([
                record.locs_score for record in records
            ])),
            "shared_ratio": shared / n,
            "erasable_ratio": (n - shared) / n,
            "audit_rate": audited / n,
        }

    def _server_objective_step(
        self,
        theta_s_before: StateDict,
        theta_eff_before: StateDict,
        theta_s_routed: StateDict,
        deltas: Dict[int, StateDict],
        weights: Dict[int, float],
        measured_locs_penalty: float,
    ) -> tuple[StateDict, Dict[str, float]]:
        """Apply the minimum server-side differentiable Eq. 21 correction.

        Client deltas remain fixed outputs of local task SGD.  With
        ``lambda_s > 0``, leaf copies of the pre-round shared state receive
        gradients from the reference task loss and, for the exact audited
        pairs, the tensor-valued LOCS loss.  On a non-audit round L_LOCS is a
        graph-connected zero.  The correction is added to the already routed
        Eq. 29 state. A zero LOCS weight bypasses this correction and
        therefore follows the exact legacy aggregation path.
        """
        lambda_s = float(self.cfg["router"].get("lambda_s", 0.0))
        context = self.router.last_locs_context
        if lambda_s <= 0.0:
            task_candidate = fedavg(theta_eff_before, deltas, weights)
            with torch.no_grad():
                task_loss = self._task_loss_tensor(task_candidate)
            task_value = float(task_loss)
            locs_value = float(measured_locs_penalty)
            return theta_s_routed, {
                "task_loss": task_value,
                "locs_penalty": locs_value,
                "total_loss": task_value + lambda_s * locs_value,
                "locs_gradient_norm": 0.0,
                "total_gradient_norm": 0.0,
                "server_objective_applied": 0.0,
            }

        parameter_names = set(dict(self.model.named_parameters()))
        theta_s_leaves: StateDict = {}
        for name, value in theta_s_before.items():
            candidate = value.clone()
            if name in parameter_names and candidate.is_floating_point():
                candidate.requires_grad_(True)
            theta_s_leaves[name] = candidate

        # The predictive candidate is the next effective FedAvg model:
        # theta_s (trainable base) + existing erasable memory + all local
        # client updates. Routing only changes where that update is stored.
        effective_base = {
            name: theta_s_leaves[name] + (
                theta_eff_before[name] - theta_s_before[name]
            )
            for name in theta_s_before
        }
        task_candidate = fedavg(effective_base, deltas, weights)
        task_loss = self._task_loss_tensor(task_candidate)

        if context is None:
            raise RuntimeError("Router did not expose the LOCS audit context")
        probe = RepresentationProbe(self.model, self.partitioner)
        locs_loss = differentiable_locs_loss(
            probe,
            theta_s_leaves,
            context.masked_updates,
            context.weights,
            context.audited_pairs,
            self.X_ref,
            context.eta,
            context.eps,
        )
        weighted_locs = lambda_s * locs_loss
        trainable = [
            theta_s_leaves[name]
            for name in theta_s_before
            if theta_s_leaves[name].requires_grad
        ]
        locs_gradients = torch.autograd.grad(
            weighted_locs,
            trainable,
            retain_graph=True,
            allow_unused=True,
        )
        locs_grad_sq = locs_loss.new_zeros(())
        for gradient in locs_gradients:
            if gradient is not None:
                locs_grad_sq = locs_grad_sq + gradient.pow(2).sum()
        locs_gradient_norm = locs_grad_sq.sqrt()

        total_loss = task_loss + weighted_locs
        if not torch.isfinite(total_loss):
            raise FloatingPointError("Non-finite server L_total")
        total_loss.backward()

        total_grad_sq = total_loss.new_zeros(())
        for parameter in trainable:
            if parameter.grad is not None:
                if not torch.isfinite(parameter.grad).all():
                    raise FloatingPointError("Non-finite gradient in server L_total")
                total_grad_sq = total_grad_sq + parameter.grad.pow(2).sum()
        total_gradient_norm = total_grad_sq.sqrt()
        grad_clip = float(self.cfg["federation"].get("grad_clip_norm", 0.0))
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(trainable, grad_clip)

        server_lr = float(self.cfg["federation"]["lr"])
        updated: StateDict = {}
        for name, routed_value in theta_s_routed.items():
            gradient = theta_s_leaves[name].grad
            value = (
                routed_value - server_lr * gradient
                if gradient is not None else routed_value
            )
            updated[name] = value.detach().clone()

        # Logging conversion happens only after L_total.backward().
        task_value = float(task_loss.detach())
        locs_value = float(locs_loss.detach())
        return updated, {
            "task_loss": task_value,
            "locs_penalty": locs_value,
            "total_loss": task_value + lambda_s * locs_value,
            "locs_gradient_norm": float(locs_gradient_norm.detach()),
            "total_gradient_norm": float(total_gradient_norm.detach()),
            "server_objective_applied": 1.0,
        }

    def _record_round_metrics(
        self,
        t: int,
        objective: Dict[str, float],
        records: List[RoutingRecord],
    ) -> Dict[str, float]:
        lambda_s = float(self.cfg["router"].get("lambda_s", 0.0))
        diagnostics = self._round_routing_summary(records)
        info = {"round": t, **objective, **diagnostics}
        for name, value in info.items():
            if name != "round" and not np.isfinite(value):
                raise FloatingPointError(
                    f"Non-finite round metric {name}={value} at round {t}"
                )
        for name, value in self.theta_s.items():
            if value.is_floating_point() and not torch.isfinite(value).all():
                raise FloatingPointError(
                    f"Non-finite shared parameter {name} at round {t}"
                )

        self.task_losses.append(objective["task_loss"])
        self.locs_penalties.append(objective["locs_penalty"])
        self.weighted_locs_penalties.append(
            lambda_s * objective["locs_penalty"]
        )
        self.total_losses.append(objective["total_loss"])
        self.locs_gradient_norms.append(objective["locs_gradient_norm"])
        self.round_training_history.append(info)
        return info

    # ------------------------------------------------------------------
    def run_round(self, t: int, rng: np.random.Generator) -> Dict[str, float]:
        fed = self.cfg["federation"]
        n_participants = max(1, int(round(fed["participation"] * len(self.clients))))
        participating = sorted(
            rng.choice(len(self.clients), size=n_participants, replace=False).tolist()
        )

        theta_eff_t = self.theta_eff
        deltas: Dict[int, StateDict] = {}
        n_samples: Dict[int, int] = {}
        for cid in participating:
            delta, n_i = self.clients[cid].local_update(self.model, theta_eff_t)  # Eq. 2
            deltas[cid] = delta
            n_samples[cid] = n_i
        weights = client_weights(n_samples)  # w_j = n_j / Σ n_q
        self.costs.add_round(deltas, theta_eff_t, len(participating))

        if not self.use_router:
            # Standard FedAvg path (baseline — kept fully separate)
            self.theta_s = fedavg(self.theta_s, deltas, weights)
            with torch.no_grad():
                task_value = float(self._task_loss_tensor(self.theta_s))
            return self._record_round_metrics(
                t,
                {
                    "task_loss": task_value,
                    "locs_penalty": 0.0,
                    "total_loss": task_value,
                    "locs_gradient_norm": 0.0,
                    "total_gradient_norm": 0.0,
                    "server_objective_applied": 0.0,
                },
                [],
            )

        t0 = time.perf_counter()
        theta_s_before = self.theta_s
        shared_blocks, erasable_blocks, records, locs_pen = self.router.route(
            t, theta_eff_t, theta_s_before, deltas, weights, self.X_ref, self.y_ref
        )
        self.routing_records.extend(records)

        # Eq. 29 — aggregate only shared contributions into θ_s.
        shared_state = {
            i: self.partitioner.merge(shared_blocks[i]) for i in shared_blocks
        }
        theta_s_routed = router_shared_update(theta_s_before, shared_state, weights)
        self.theta_s, objective = self._server_objective_step(
            theta_s_before,
            theta_eff_t,
            theta_s_routed,
            deltas,
            weights,
            locs_pen,
        )
        self.costs.add_routing_time(time.perf_counter() - t0)

        # Eq. 30 — accumulate each client's erasable component into E_i.
        for i, blocks in erasable_blocks.items():
            # Apply the same FedAvg client weight to both routed halves.
            # This preserves sum_i w_i(shared_i + erase_i) = sum_i w_i delta_i.
            weighted_blocks = {bid: weights[i] * vec for bid, vec in blocks.items()}
            self.memory.update(i, weighted_blocks)

        self._append_log(records)
        return self._record_round_metrics(t, objective, records)

    def routing_summary(self) -> Dict[str, float]:
        """Aggregate paper-facing Knowledge Router diagnostics."""
        records = self.routing_records
        if not records:
            return {
                "shared_ratio": 0.0, "erasable_ratio": 0.0, "audit_rate": 0.0,
                "agreement_score_mean": 0.0, "usefulness_score_mean": 0.0,
                "redundancy_score_mean": 0.0, "locs_stability_mean": 0.0,
            }
        n = len(records)
        shared = sum(r.routing_decision == "shared" for r in records)
        audited = sum(r.redundancy_refreshed or r.locs_refreshed for r in records)
        return {
            "shared_ratio": shared / n,
            "erasable_ratio": (n - shared) / n,
            "audit_rate": audited / n,
            "agreement_score_mean": float(np.mean([r.agreement_score for r in records])),
            "usefulness_score_mean": float(np.mean([r.usefulness_score for r in records])),
            "redundancy_score_mean": float(np.mean([r.redundancy_score for r in records])),
            "locs_stability_mean": float(np.mean([r.locs_score for r in records])),
            "usefulness_calibration_mae": (
                float(np.mean([
                    r.usefulness_approximation_error for r in records
                    if r.usefulness_approximation_error is not None
                ]))
                if any(r.usefulness_approximation_error is not None for r in records)
                else 0.0
            ),
        }

    # ------------------------------------------------------------------
    def train(self, X_test: torch.Tensor, y_test: torch.Tensor, verbose: bool = True) -> None:
        rng = np.random.default_rng(self.cfg.get("training_seed", self.cfg["seed"]))
        early = self.cfg["federation"].get("early_stopping", {})
        early_enabled = bool(early.get("enabled", False))
        monitor = str(early.get("monitor", "f1_macro"))
        patience = int(early.get("patience", 6))
        min_rounds = int(early.get("min_rounds", 10))
        min_delta = float(early.get("min_delta", 0.0))
        deletion_cfg = early.get("deletion_aware", {})
        # Deletion-aware selection applies only to the routed model. The
        # gold-standard retraining server already excludes the forget client,
        # so previewing deletion there is both unnecessary and invalid.
        deletion_enabled = (
            early_enabled
            and self.use_router
            and bool(deletion_cfg.get("enabled", False))
        )
        deletion_monitor = str(deletion_cfg.get("monitor", monitor))
        min_pre_score = float(deletion_cfg.get("min_pre_score", 0.0))
        min_post_score = float(deletion_cfg.get("min_post_score", 0.0))
        max_drop = float(deletion_cfg.get("max_drop", float("inf")))
        deletion_clients = []
        if deletion_enabled:
            client_setting = deletion_cfg.get("clients", "forget_client")
            if client_setting == "all":
                deletion_clients = [client.client_id for client in self.clients]
            elif client_setting == "forget_client":
                deletion_clients = [int(self.cfg["unlearning"]["forget_client"])]
            elif isinstance(client_setting, list):
                deletion_clients = [int(client_id) for client_id in client_setting]
            else:
                raise ValueError(
                    "early_stopping.deletion_aware.clients must be 'all', "
                    "'forget_client', or a list of client IDs"
                )
            valid_clients = {client.client_id for client in self.clients}
            unknown_clients = set(deletion_clients) - valid_clients
            if unknown_clients:
                raise ValueError(
                    f"Unknown deletion-validation clients: {sorted(unknown_clients)}"
                )
        best_score = float("-inf")
        best_candidate = None
        stale_rounds = 0
        best_state = None
        for t in range(self.cfg["federation"]["rounds"]):
            info = self.run_round(t, rng)
            self.rounds_executed = t + 1
            if early_enabled:
                ref_report = classification_report(
                    self.model, self.theta_eff, self.X_ref, self.y_ref
                )
                if monitor not in ref_report:
                    raise KeyError(f"Unknown early-stopping metric '{monitor}'")
                score = float(ref_report[monitor])
                candidate = {
                    "pre_score": score,
                    "deletion_score": score,
                    "deletion_drop": 0.0,
                    "safe": True,
                    "worst_client": None,
                }
                if deletion_enabled:
                    t_validation = time.perf_counter()
                    deletion_scores = {}
                    for client_id in deletion_clients:
                        detached = preview_detach(self.theta_s, self.memory, client_id)
                        detached_report = classification_report(
                            self.model, detached, self.X_ref, self.y_ref
                        )
                        if deletion_monitor not in detached_report:
                            raise KeyError(
                                f"Unknown deletion-aware metric '{deletion_monitor}'"
                            )
                        deletion_scores[client_id] = float(detached_report[deletion_monitor])
                    self.costs.add_deletion_validation_time(
                        time.perf_counter() - t_validation
                    )
                    worst_client = min(deletion_scores, key=deletion_scores.get)
                    deletion_score = deletion_scores[worst_client]
                    deletion_drop = max(0.0, score - deletion_score)
                    safe = (
                        score >= min_pre_score
                        and deletion_score >= min_post_score
                        and deletion_drop <= max_drop
                    )
                    candidate = {
                        "pre_score": score,
                        "deletion_score": deletion_score,
                        "deletion_drop": deletion_drop,
                        "safe": safe,
                        "worst_client": worst_client,
                    }
                    self.deletion_validation_history.append({
                        "round": t,
                        "pre_score": score,
                        "deletion_scores": deletion_scores,
                        "worst_client": worst_client,
                        "worst_score": deletion_score,
                        "drop": deletion_drop,
                        "safe": safe,
                    })
                if (
                    deletion_candidate_better(candidate, best_candidate, min_delta)
                    if deletion_enabled else score > best_score + min_delta
                ):
                    best_score = score
                    best_candidate = candidate
                    stale_rounds = 0
                    best_state = {
                        "round": t,
                        "theta_s": {n: v.clone() for n, v in self.theta_s.items()},
                        "memory": self.memory.state_dict(),
                        "R_cache": copy.deepcopy(self.router.R_cache),
                        "I_cache": copy.deepcopy(self.router.I_cache),
                        "routing_records": list(self.routing_records),
                    }
                else:
                    stale_rounds += 1
            if verbose:
                rep = classification_report(self.model, self.theta_eff, X_test, y_test)
                mem_kb = self.memory.size_bytes() / 1024
                print(
                    f"[round {t:03d}] acc={rep['accuracy']:.4f} f1={rep['f1_macro']:.4f} "
                    f"L_task={info['task_loss']:.5f} "
                    f"L_LOCS={info['locs_penalty']:.5f} "
                    f"L_total={info['total_loss']:.5f} "
                    f"I={info['locs_stability_mean']:.4f} "
                    f"A={info['agreement_score_mean']:.4f} "
                    f"U={info['usefulness_score_mean']:.4f} "
                    f"R={info['redundancy_score_mean']:.4f} "
                    f"shared={info['shared_ratio']:.3f} "
                    f"audit={info['audit_rate']:.3f} "
                    f"E-mem={mem_kb:.1f}KB"
                    + (
                        f" ref-del-{deletion_monitor}={candidate['deletion_score']:.4f} "
                        f"safe={candidate['safe']}"
                        if early_enabled and deletion_enabled else ""
                    )
                )
            if early_enabled and self.rounds_executed >= min_rounds and stale_rounds >= patience:
                if verbose:
                    print(f"[early-stop] round={t:03d} best_round={best_state['round']:03d} "
                          f"ref_{monitor}={best_score:.4f}"
                          + (
                              f" ref_del_{deletion_monitor}="
                              f"{best_candidate['deletion_score']:.4f} "
                              f"safe={best_candidate['safe']}"
                              if deletion_enabled else ""
                          ))
                break

        if early_enabled and best_state is not None:
            self.best_round = int(best_state["round"])
            self.best_validation_score = best_score
            if deletion_enabled and best_candidate is not None:
                self.best_deletion_validation_score = float(best_candidate["deletion_score"])
                self.best_deletion_validation_drop = float(best_candidate["deletion_drop"])
                self.best_deletion_safe = bool(best_candidate["safe"])
                worst_client = best_candidate["worst_client"]
                self.best_deletion_client = (
                    int(worst_client) if worst_client is not None else None
                )
            self.theta_s = best_state["theta_s"]
            self.memory.load_state_dict(best_state["memory"])
            self.router.R_cache = best_state["R_cache"]
            self.router.I_cache = best_state["I_cache"]
            self.routing_records = best_state["routing_records"]
            self._rewrite_log()
