"""Federated data partitioning.

Splits the dataset into:
  * a global held-out test set,
  * a small server reference set D_ref (Sec. 4.2 — public/server-approved,
    disjoint from every client's private data),
  * N client subsets D_i partitioned NON-IID while preserving the
    attack-class labels (label-aware Dirichlet allocation).

Schemes
-------
dirichlet : classic label-Dirichlet non-IID split. For every class, the
            class's samples are distributed across clients with
            proportions ~ Dir(beta). Lower beta => more skew. Every class
            keeps its label; nothing is re-labelled or dropped.
shards    : sort-by-label shard assignment (pathological non-IID).
iid       : uniform random split (baseline/sanity).
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


def train_ref_test_split(
    n: int, ref_fraction: float, test_fraction: float, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = rng.permutation(n)
    n_test = int(n * test_fraction)
    n_ref = int(n * ref_fraction)
    test_idx = idx[:n_test]
    ref_idx = idx[n_test : n_test + n_ref]
    train_idx = idx[n_test + n_ref :]
    return train_idx, ref_idx, test_idx


def dirichlet_partition(
    y: np.ndarray,
    train_idx: np.ndarray,
    n_clients: int,
    beta: float,
    min_per_client: int,
    rng: np.random.Generator,
    max_tries: int = 50,
) -> List[np.ndarray]:
    """Label-preserving Dirichlet non-IID partition of ``train_idx``."""
    classes = np.unique(y[train_idx])
    for _ in range(max_tries):
        client_bins: List[List[int]] = [[] for _ in range(n_clients)]
        for cls in classes:
            cls_idx = train_idx[y[train_idx] == cls]
            cls_idx = rng.permutation(cls_idx)
            props = rng.dirichlet(np.full(n_clients, beta))
            cuts = (np.cumsum(props)[:-1] * len(cls_idx)).astype(int)
            for cid, part in enumerate(np.split(cls_idx, cuts)):
                client_bins[cid].extend(part.tolist())
        sizes = [len(b) for b in client_bins]
        if min(sizes) >= min_per_client:
            return [np.array(sorted(b), dtype=np.int64) for b in client_bins]
    raise RuntimeError(
        f"Could not satisfy min_per_client={min_per_client} after {max_tries} tries; "
        "lower min_per_client or raise beta."
    )


def shards_partition(
    y: np.ndarray, train_idx: np.ndarray, n_clients: int, rng: np.random.Generator
) -> List[np.ndarray]:
    order = train_idx[np.argsort(y[train_idx], kind="stable")]
    n_shards = 2 * n_clients
    shards = np.array_split(order, n_shards)
    assign = rng.permutation(n_shards)
    out = []
    for cid in range(n_clients):
        take = [shards[assign[2 * cid]], shards[assign[2 * cid + 1]]]
        out.append(np.sort(np.concatenate(take)).astype(np.int64))
    return out


def iid_partition(train_idx: np.ndarray, n_clients: int, rng: np.random.Generator) -> List[np.ndarray]:
    idx = rng.permutation(train_idx)
    return [np.sort(p).astype(np.int64) for p in np.array_split(idx, n_clients)]


def concentrate_rare_class(
    parts: List[np.ndarray],
    y: np.ndarray,
    rare_class: int,
    target_client: int,
    share: float,
    rng: np.random.Generator,
) -> List[np.ndarray]:
    """Move ``share`` of a rare class's samples onto one client.

    Used in synthetic unlearning experiments so that one client owns a
    clearly client-attributable pattern. Labels are untouched.
    """
    pooled = np.concatenate(parts)
    rare_all = pooled[y[pooled] == rare_class]
    n_move = int(share * len(rare_all))
    move = set(rng.permutation(rare_all)[:n_move].tolist())
    new_parts = []
    for cid, p in enumerate(parts):
        keep = np.array([i for i in p if i not in move or cid == target_client], dtype=np.int64)
        new_parts.append(keep)
    tgt = new_parts[target_client]
    add = np.array(sorted(move - set(tgt.tolist())), dtype=np.int64)
    new_parts[target_client] = np.sort(np.concatenate([tgt, add]))
    return new_parts


def build_partitions(cfg: dict, y: np.ndarray) -> Dict:
    fed = cfg["federation"]
    rng = np.random.default_rng(fed["partition"].get("seed", cfg["seed"]))
    train_idx, ref_idx, test_idx = train_ref_test_split(
        len(y), fed["ref_fraction"], fed["test_fraction"], rng
    )
    scheme = fed["partition"]["scheme"]
    if scheme == "dirichlet":
        parts = dirichlet_partition(
            y, train_idx, fed["n_clients"], fed["partition"]["beta"],
            fed["partition"]["min_per_client"], rng,
        )
    elif scheme == "shards":
        parts = shards_partition(y, train_idx, fed["n_clients"], rng)
    elif scheme == "iid":
        parts = iid_partition(train_idx, fed["n_clients"], rng)
    else:
        raise KeyError(f"Unknown partition scheme '{scheme}'")

    if cfg["dataset"]["name"] == "synthetic":
        rc = cfg["dataset"]["synthetic"].get("rare_class")
        if rc is not None:
            parts = concentrate_rare_class(
                parts, y, rc,
                fed["partition"].get("rare_class_client", 0),
                fed["partition"].get("rare_class_share", 0.9),
                rng,
            )

    return {"clients": parts, "ref": ref_idx, "test": test_idx, "train": train_idx}
