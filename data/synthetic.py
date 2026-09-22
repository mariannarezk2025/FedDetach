"""Synthetic tabular dataset for pipeline verification (Step 7 of the plan).

Mimics the *shape* of DataSense CIC IIoT 2025 (66 standardized numeric
features, benign + 7 attack categories) so the exact same federated /
routing / unlearning code path runs unchanged when the real CSVs are
plugged in. One class ("rare_class") can be concentrated on a single
client by the partitioner, giving a clean client-attributable signal for
unlearning experiments.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np


def load_synthetic(cfg: dict) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    scfg = cfg["dataset"]["synthetic"]
    rng = np.random.default_rng(cfg.get("seed", 0))
    n, d, c = scfg["n_samples"], scfg["n_features"], scfg["n_classes"]
    sep = scfg.get("class_sep", 1.5)

    centers = rng.normal(0.0, sep, size=(c, d))
    y = rng.integers(0, c, size=n)
    X = centers[y] + rng.normal(0.0, 1.0, size=(n, d))

    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd[sd < 1e-12] = 1.0
    X = ((X - mu) / sd).astype(np.float32)

    class_names = ["benign", "recon", "dos", "ddos", "web", "mitm", "bruteforce", "malware"][:c]
    while len(class_names) < c:
        class_names.append(f"class_{len(class_names)}")
    return X, y.astype(np.int64), class_names
