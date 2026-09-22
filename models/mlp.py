"""Tabular MLP classifier + model registry.

The architecture doc leaves the base network open ("attention head,
feature group, layer fragment, ..." — Sec. 3.1); an MLP is the natural
first model for the tabular DataSense features. The block partitioner
(federated/block_partition.py) is model-agnostic, so swapping in another
model requires no router/unlearning change.
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, hidden: List[int], dropout: float = 0.0):
        super().__init__()
        layers: List[nn.Module] = []
        prev = in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(prev, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


class ResidualBlock(nn.Module):
    """LayerNorm residual block without running-statistic buffers."""

    def __init__(self, width: int, dropout: float):
        super().__init__()
        self.linear1 = nn.Linear(width, width)
        self.linear2 = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.norm(x + self.dropout(residual))


class ResidualMLP(nn.Module):
    """Higher-capacity tabular MLP compatible with router block partitioning."""

    def __init__(
        self, in_dim: int, n_classes: int, width: int = 256,
        n_blocks: int = 3, dropout: float = 0.1,
    ):
        super().__init__()
        self.input = nn.Linear(in_dim, width)
        self.activation = nn.GELU()
        self.blocks = nn.ModuleList(
            [ResidualBlock(width, dropout) for _ in range(n_blocks)]
        )
        self.head = nn.Linear(width, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.activation(self.input(x))
        for block in self.blocks:
            x = block(x)
        return self.head(x)


def build_model(cfg: dict, in_dim: int, n_classes: int) -> nn.Module:
    name = cfg["model"]["name"]
    if name == "mlp":
        return MLP(in_dim, n_classes, cfg["model"]["hidden"], cfg["model"].get("dropout", 0.0))
    if name == "residual_mlp":
        return ResidualMLP(
            in_dim,
            n_classes,
            width=int(cfg["model"].get("width", 256)),
            n_blocks=int(cfg["model"].get("n_blocks", 3)),
            dropout=float(cfg["model"].get("dropout", 0.1)),
        )
    raise KeyError(f"Unknown model '{name}'")
