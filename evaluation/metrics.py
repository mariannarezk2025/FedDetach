"""Evaluation utilities for predictive quality, unlearning, and cost.

Classification quality : accuracy, precision, recall, F1 (macro).
Unlearning quality     : retained-data accuracy, forgotten-client
                         performance, distance from retraining
                         (see unlearning/verification.py).
Costs                  : unlearning wall-clock time, communication bytes,
                         server routing compute time, erasable-memory
                         storage bytes (from ErasableMemory.size_bytes).
"""
from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)

StateDict = Dict[str, torch.Tensor]
BENIGN_CLASS_ALIASES = {"benign", "normal"}
INFERENCE_BATCH_SIZE = 8192


def benign_class_index(class_names: Sequence[str]) -> Optional[int]:
    """Index of the benign/normal class, or None when the label set has none."""
    return next(
        (
            index
            for index, name in enumerate(class_names)
            if str(name).strip().casefold() in BENIGN_CLASS_ALIASES
        ),
        None,
    )


@torch.no_grad()
def predict(model: nn.Module, theta: StateDict, X: torch.Tensor) -> np.ndarray:
    return predict_proba(model, theta, X).argmax(axis=1)


@torch.no_grad()
def predict_proba(model: nn.Module, theta: StateDict, X: torch.Tensor) -> np.ndarray:
    m = copy.deepcopy(model)
    m.load_state_dict(theta)
    m.eval()
    batches = [
        torch.softmax(m(X[start : start + INFERENCE_BATCH_SIZE]), dim=1).cpu()
        for start in range(0, len(X), INFERENCE_BATCH_SIZE)
    ]
    if not batches:
        raise ValueError("Cannot evaluate an empty dataset")
    return torch.cat(batches).numpy()


@torch.no_grad()
def classification_report(
    model: nn.Module,
    theta: StateDict,
    X: torch.Tensor,
    y: torch.Tensor,
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    probabilities = predict_proba(model, theta, X)
    yp = probabilities.argmax(axis=1)
    yt = y.cpu().numpy()
    labels = np.arange(probabilities.shape[1])
    names = class_names or [str(i) for i in labels]
    precision, recall, f1, support = precision_recall_fscore_support(
        yt, yp, labels=labels, zero_division=0
    )
    per_class = {
        names[i]: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i in range(len(labels))
    }
    # Binary intrusion-detection view: benign is negative, every attack
    # category is positive. These complement (not replace) multiclass metrics.
    benign_idx = benign_class_index(names)
    report: Dict[str, Any] = {
        "accuracy": float(accuracy_score(yt, yp)),
        "balanced_accuracy": float(
            recall_score(
                yt, yp, labels=np.unique(yt), average="macro", zero_division=0
            )
        ),
        "precision_macro": float(precision_score(yt, yp, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(yt, yp, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(yt, yp, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(yt, yp, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(yt, yp, average="weighted", zero_division=0)),
        "matthews_corrcoef": float(matthews_corrcoef(yt, yp)),
        "cohen_kappa": float(cohen_kappa_score(yt, yp)),
        "log_loss": float(log_loss(yt, probabilities, labels=labels)),
        "confusion_matrix": confusion_matrix(yt, yp, labels=labels).tolist(),
        "per_class": per_class,
    }
    if benign_idx is None:
        # Binary attack metrics have no defensible definition without a
        # negative class. In particular, never assume sorted class index 0 is
        # benign: Edge-IIoTset calls the negative class "Normal".
        report.update({
            "attack_precision": None,
            "attack_recall": None,
            "attack_matthews_corrcoef": None,
            "false_positive_rate": None,
        })
    else:
        attack_true = (yt != benign_idx).astype(np.int64)
        attack_pred = (yp != benign_idx).astype(np.int64)
        tn, fp, _fn, _tp = confusion_matrix(
            attack_true, attack_pred, labels=[0, 1]
        ).ravel()
        report.update({
            "attack_precision": float(
                precision_score(attack_true, attack_pred, zero_division=0)
            ),
            "attack_recall": float(
                recall_score(attack_true, attack_pred, zero_division=0)
            ),
            "attack_matthews_corrcoef": float(
                matthews_corrcoef(attack_true, attack_pred)
            ),
            "false_positive_rate": float(fp / max(fp + tn, 1)),
        })
    # Some client partitions do not contain every class, for which multiclass
    # ROC-AUC is undefined. Keep the field explicit instead of failing a run.
    present_labels = np.unique(yt)
    try:
        if len(present_labels) != len(labels):
            raise ValueError("ROC-AUC is undefined because this subset omits classes")
        report["roc_auc_ovr_macro"] = float(
            roc_auc_score(yt, probabilities, labels=labels, multi_class="ovr", average="macro")
        )
        report["roc_auc_ovr_weighted"] = float(
            roc_auc_score(yt, probabilities, labels=labels, multi_class="ovr", average="weighted")
        )
    except ValueError:
        report["roc_auc_ovr_macro"] = None
        report["roc_auc_ovr_weighted"] = None
    return report


def state_dict_bytes(sd: StateDict) -> int:
    return sum(v.numel() * v.element_size() for v in sd.values())


class CostTracker:
    """Accumulates communication / computation costs across rounds."""

    def __init__(self) -> None:
        self.communication_bytes = 0
        self.server_routing_seconds = 0.0
        self.deletion_validation_seconds = 0.0

    def add_round(self, uplink_states: Dict[int, StateDict], downlink_state: StateDict, n_clients: int):
        self.communication_bytes += sum(state_dict_bytes(s) for s in uplink_states.values())
        self.communication_bytes += state_dict_bytes(downlink_state) * n_clients

    def add_routing_time(self, seconds: float):
        self.server_routing_seconds += seconds

    def add_deletion_validation_time(self, seconds: float):
        self.deletion_validation_seconds += seconds

    def summary(self) -> Dict[str, float]:
        return {
            "communication_bytes": self.communication_bytes,
            "server_routing_seconds": self.server_routing_seconds,
            "deletion_validation_seconds": self.deletion_validation_seconds,
            "server_overhead_seconds": (
                self.server_routing_seconds + self.deletion_validation_seconds
            ),
        }
