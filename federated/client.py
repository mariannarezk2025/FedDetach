"""Federated client (Sec. 3.1).

At round t the client receives θ_eff^t, trains locally on its private
D_i, and returns only the update

    Δ_i^t = θ_i^{t+1} − θ_eff^t        # Eq. 2

(no raw samples leave the client).
"""
from __future__ import annotations

import copy
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

StateDict = Dict[str, torch.Tensor]


class FederatedClient:
    def __init__(self, client_id: int, X: np.ndarray, y: np.ndarray, cfg: dict):
        self.client_id = client_id
        self.n_samples = len(y)
        self.cfg = cfg
        self.dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))

    def local_update(self, model: nn.Module, theta_eff: StateDict) -> Tuple[StateDict, int]:
        """Run local training from θ_eff^t and return (Δ_i^t, n_i)."""
        fed = self.cfg["federation"]
        local = copy.deepcopy(model)
        local.load_state_dict(theta_eff)
        local.train()
        momentum = float(fed.get("momentum", 0.0))
        opt = torch.optim.SGD(
            local.parameters(),
            lr=fed["lr"],
            momentum=momentum,
            weight_decay=float(fed.get("weight_decay", 0.0)),
            nesterov=bool(fed.get("nesterov", False) and momentum > 0.0),
        )
        configured_weights = fed.get("resolved_class_weights")
        class_weights = (
            torch.tensor(configured_weights, dtype=torch.float32)
            if configured_weights is not None else None
        )
        loss_fn = nn.CrossEntropyLoss(
            weight=class_weights,
            label_smoothing=float(fed.get("label_smoothing", 0.0)),
        )
        grad_clip = float(fed.get("grad_clip_norm", 0.0))
        loader = DataLoader(self.dataset, batch_size=fed["batch_size"], shuffle=True)
        for _ in range(fed["local_epochs"]):
            for xb, yb in loader:
                opt.zero_grad()
                loss_fn(local(xb), yb).backward()
                if grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(local.parameters(), grad_clip)
                opt.step()
        # Eq. 2 — Δ_i^t = θ_i^{t+1} − θ_eff^t
        delta = {
            n: (p.detach() - theta_eff[n]).clone()
            for n, p in local.state_dict().items()
        }
        return delta, self.n_samples
