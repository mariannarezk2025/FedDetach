"""Erasable client memory E_i (Sec. 2 Eq. 1, Sec. 7 Eq. 29, Sec. 9).

E_i is NOT a duplicate network per client. It is stored as blockwise
residual tensors (flat vectors keyed by block id). The server supplies the
FedAvg-weighted erasable contribution, accumulated as

    E_i^{t+1} = E_i^t + w_i Δ_i^erase    # FedAvg-consistent Eq. 29

Each client also carries a routing coefficient g_i (Eq. 35): the
effective model includes g_i · E_i, so setting g_i = 0 structurally
disconnects the client's erasable knowledge without touching θ_s or the
other clients' residuals.

API (task spec §9): retrieve, update, deactivate, delete, storage size.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch

from federated.block_partition import BlockPartitioner

BlockVecs = Dict[str, torch.Tensor]


class ErasableMemory:
    def __init__(self, partitioner: BlockPartitioner):
        self.partitioner = partitioner
        self._store: Dict[int, BlockVecs] = {}   # client_id -> {block_id -> flat residual}
        self._gates: Dict[int, float] = {}       # client_id -> g_i (Eq. 35)

    # ------------------------------------------------------------- update
    def update(self, client_id: int, erase_blocks: BlockVecs) -> None:
        """Accumulate a server-supplied FedAvg-weighted erasable update."""
        mem = self._store.setdefault(client_id, {})
        self._gates.setdefault(client_id, 1.0)
        for bid, vec in erase_blocks.items():
            mem[bid] = mem[bid] + vec if bid in mem else vec.clone()

    # ----------------------------------------------------------- retrieve
    def get(self, client_id: int) -> Optional[BlockVecs]:
        return self._store.get(client_id)

    def gate(self, client_id: int) -> float:
        return self._gates.get(client_id, 1.0)

    def active_clients(self) -> List[int]:
        return [i for i in self._store if self._gates.get(i, 1.0) != 0.0]

    def state_dict_of(self, client_id: int) -> Dict[str, torch.Tensor]:
        """E_i expanded to a parameter-shaped state dict (scaled by g_i)."""
        mem = self._store.get(client_id, {})
        g = self._gates.get(client_id, 1.0)
        return {n: g * v for n, v in self.partitioner.merge(mem).items()}

    def sum_active(self) -> Dict[str, torch.Tensor]:
        """Σ_i g_i E_i over all stored clients (Eq. 30 / Eq. 36 term)."""
        agg: Dict[str, torch.Tensor] = {}
        for cid in self._store:
            sd = self.state_dict_of(cid)
            for n, v in sd.items():
                agg[n] = agg[n] + v if n in agg else v.clone()
        return agg

    # --------------------------------------------------------- deactivate
    def deactivate(self, client_id: int) -> None:
        """Eq. 35 — g_i = 0 (disconnect E_i without deleting it)."""
        self._gates[client_id] = 0.0

    # ------------------------------------------------------------- delete
    def delete(self, client_id: int) -> None:
        """Eq. 34 — E_i → ∅ (remove the residual entirely)."""
        self._store.pop(client_id, None)
        self._gates.pop(client_id, None)

    # --------------------------------------------------------------- size
    def size_bytes(self, client_id: Optional[int] = None) -> int:
        """Storage cost report (task spec §14: erasable-memory storage cost)."""
        def one(cid: int) -> int:
            return sum(v.numel() * v.element_size() for v in self._store.get(cid, {}).values())
        if client_id is not None:
            return one(client_id)
        return sum(one(cid) for cid in self._store)

    # ---------------------------------------------------------- persistence
    def state_dict(self) -> Dict[str, Any]:
        """Serializable erasable-memory checkpoint for later requests."""
        return {
            "version": 1,
            "partition_scheme": self.partitioner.scheme,
            "block_ids": list(self.partitioner.block_ids),
            "store": {
                int(cid): {bid: vec.detach().cpu().clone() for bid, vec in blocks.items()}
                for cid, blocks in self._store.items()
            },
            "gates": {int(cid): float(gate) for cid, gate in self._gates.items()},
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore memory and validate compatibility with the partitioner."""
        expected = list(self.partitioner.block_ids)
        found = list(state.get("block_ids", []))
        if found != expected:
            raise ValueError(f"Erasable-memory blocks do not match model: {found} != {expected}")
        scheme = state.get("partition_scheme")
        if scheme != self.partitioner.scheme:
            raise ValueError(
                f"Erasable-memory scheme '{scheme}' != '{self.partitioner.scheme}'"
            )
        self._store = {
            int(cid): {bid: vec.detach().clone() for bid, vec in blocks.items()}
            for cid, blocks in state.get("store", {}).items()
        }
        self._gates = {
            int(cid): float(gate) for cid, gate in state.get("gates", {}).items()
        }
