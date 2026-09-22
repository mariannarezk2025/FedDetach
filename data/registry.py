"""Dataset registry.

The federated / unlearning architecture never touches dataset specifics.
Every loader returns the same contract:

    X : np.ndarray  float32, shape (n_samples, n_features)  (standardized)
    y : np.ndarray  int64,   shape (n_samples,)
    class_names : list[str]

To plug in a new dataset, implement ``load_<name>(cfg) -> (X, y, class_names)``
and register it in ``DATASETS`` — nothing else in the codebase changes.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Tuple

import numpy as np

from data.ciciot2025 import load_ciciot2025
from data.datasense import load_datasense
from data.edge_iiotset import load_edge_iiotset
from data.synthetic import load_synthetic

LoaderFn = Callable[[dict], Tuple[np.ndarray, np.ndarray, List[str]]]

DATASETS: Dict[str, LoaderFn] = {
    "ciciot2025": load_ciciot2025,
    "datasense": load_datasense,
    "edge_iiotset": load_edge_iiotset,
    "synthetic": load_synthetic,
}


def get_dataset(cfg: dict) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    name = cfg["dataset"]["name"]
    if name not in DATASETS:
        raise KeyError(f"Unknown dataset '{name}'. Registered: {list(DATASETS)}")
    return DATASETS[name](cfg)
