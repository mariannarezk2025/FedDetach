"""Full retraining without client C_i for experimental comparison.

This is the experimental gold standard θ_retrain^{-i} ONLY. It is not
part of the proposed unlearning method — structural detachment never
retrains. Uses the standard-FedAvg server path (routing disabled) so the
baseline is a plain federation of the retained clients.
"""
from __future__ import annotations

import copy
from typing import Dict, List

import torch
import torch.nn as nn

from federated.client import FederatedClient
from federated.server import FederatedServer

StateDict = Dict[str, torch.Tensor]


def retrain_without(
    cfg: dict,
    model_template: nn.Module,
    clients: List[FederatedClient],
    forget_client: int,
    X_ref: torch.Tensor,
    y_ref: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    verbose: bool = False,
) -> StateDict:
    retained = [c for c in clients if c.client_id != forget_client]
    model = copy.deepcopy(model_template)  # same init for comparability
    server = FederatedServer(
        cfg, model, retained, X_ref, y_ref, use_router=False, log_path=None
    )
    server.train(X_test, y_test, verbose=verbose)
    return server.theta_s
