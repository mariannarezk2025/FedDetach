"""Post-detachment verification against the full-retraining reference.

The paper's Eq. 6 states the desired behavioral target:
f(x; theta_eff^{-i}) approximately equals f(x; theta_retrain^{-i}).

Implemented verification metrics (modular — add more via VERIFIERS):
  * js_divergence         — functional prediction discrepancy
  * js_distance           — square root of the JS divergence (paper metric)
  * parameter_distance    — L2 distance between θ_eff^{-i} and θ_retrain^{-i}
  * forgotten_client_gap  — accuracy on the forgotten client's data:
                            unlearned model vs retrain gold standard.

Privacy-oriented tests (e.g. membership inference) are evaluation
metrics only, not architecture components (Sec. 10); the registry makes
them easy to add later.
"""
from __future__ import annotations

import copy
from typing import Callable, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

StateDict = Dict[str, torch.Tensor]
INFERENCE_BATCH_SIZE = 8192


@torch.no_grad()
def _probs(model: nn.Module, theta: StateDict, X: torch.Tensor) -> torch.Tensor:
    m = copy.deepcopy(model)
    m.load_state_dict(theta)
    m.eval()
    batches = [
        F.softmax(m(X[start : start + INFERENCE_BATCH_SIZE]), dim=1).cpu()
        for start in range(0, len(X), INFERENCE_BATCH_SIZE)
    ]
    if not batches:
        raise ValueError("Cannot evaluate an empty dataset")
    return torch.cat(batches)


@torch.no_grad()
def js_divergence(
    model: nn.Module, theta_a: StateDict, theta_b: StateDict, X_test: torch.Tensor
) -> float:
    """Mean Jensen–Shannon divergence between two models' predictions."""
    p = _probs(model, theta_a, X_test).clamp_min(1e-12)
    q = _probs(model, theta_b, X_test).clamp_min(1e-12)
    m = 0.5 * (p + q)
    kl_pm = (p * (p / m).log()).sum(dim=1)
    kl_qm = (q * (q / m).log()).sum(dim=1)
    js = 0.5 * kl_pm + 0.5 * kl_qm
    return float(js.mean())


@torch.no_grad()
def js_distance(
    model: nn.Module, theta_a: StateDict, theta_b: StateDict, X_test: torch.Tensor
) -> float:
    """Mean Jensen–Shannon distance between two models' predictions.

    The JS distance is the square root of the JS divergence (natural log),
    computed per sample and averaged over the test set. This is the
    quantity reported as "JS distance" in Section 6.
    """
    p = _probs(model, theta_a, X_test).clamp_min(1e-12)
    q = _probs(model, theta_b, X_test).clamp_min(1e-12)
    m = 0.5 * (p + q)
    kl_pm = (p * (p / m).log()).sum(dim=1)
    kl_qm = (q * (q / m).log()).sum(dim=1)
    js = (0.5 * kl_pm + 0.5 * kl_qm).clamp_min(0.0)
    return float(js.sqrt().mean())


def parameter_distance(theta_a: StateDict, theta_b: StateDict) -> float:
    """Parameter-space distance from the full-retraining reference."""
    sq = 0.0
    for n in theta_a:
        sq += float((theta_a[n] - theta_b[n]).pow(2).sum())
    return sq ** 0.5


@torch.no_grad()
def membership_inference_auc(
    model: nn.Module,
    theta: StateDict,
    X_member: torch.Tensor,
    y_member: torch.Tensor,
    X_nonmember: torch.Tensor,
    y_nonmember: torch.Tensor,
) -> float:
    """Loss/confidence-based membership-inference attack AUC.

    Forgotten-client samples are labelled as members and held-out test
    samples as non-members. The attack score is the probability assigned to
    the true class. An AUC near 0.5 indicates weak membership evidence. The
    retrained model's AUC is the gold-standard reference for this data split.
    """
    pm = _probs(model, theta, X_member).clamp_min(1e-12)
    pn = _probs(model, theta, X_nonmember).clamp_min(1e-12)
    sm = pm.gather(1, y_member.long().view(-1, 1)).squeeze(1).cpu().numpy()
    sn = pn.gather(1, y_nonmember.long().view(-1, 1)).squeeze(1).cpu().numpy()
    labels = np.concatenate((np.ones(len(sm)), np.zeros(len(sn))))
    scores = np.concatenate((sm, sn))
    return float(roc_auc_score(labels, scores))


VERIFIERS: Dict[str, Callable] = {
    "js_divergence": js_divergence,
    "js_distance": js_distance,
    "parameter_distance": parameter_distance,
    "membership_inference_auc": membership_inference_auc,
}
