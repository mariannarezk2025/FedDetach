"""Block partitioning of a client update (Eq. 7).

    Δ_i^t = { Δ_{i,1}^t, ..., Δ_{i,K}^t }        # Eq. 7 — same update, K parts

The index k identifies one part of ONE client's update (Sec. 3.1) — not a
different client. The partitioner is modular so experiments can change the
block definition without touching the router or unlearning code:

  layer       : one block per parameterized leaf module (e.g. each Linear
                layer, weight+bias together) — "layer-level blocks".
  layer_group : K contiguous groups of leaf modules — "groups of layers".
  chunk       : the flattened parameter vector cut into K equal chunks
                (representation-agnostic; LOCS then uses the logits).

New schemes (attention heads, adapter blocks, representation groups, ...)
are added by registering another ``_build_<scheme>`` — the rest of the
pipeline only ever sees block ids and flat tensors.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

StateDict = Dict[str, torch.Tensor]
BlockDict = "OrderedDict[str, torch.Tensor]"


def _leaf_modules_with_params(model: nn.Module) -> List[Tuple[str, nn.Module]]:
    out = []
    for name, mod in model.named_modules():
        if len(list(mod.children())) == 0 and any(True for _ in mod.parameters(recurse=False)):
            out.append((name, mod))
    return out


class BlockPartitioner:
    """Maps between per-parameter state-dict deltas and flat per-block vectors."""

    def __init__(self, model: nn.Module, scheme: str = "layer_group", n_groups: int = 4):
        self.scheme = scheme
        self.param_shapes: "OrderedDict[str, torch.Size]" = OrderedDict(
            (n, p.shape) for n, p in model.named_parameters()
        )
        self.blocks: "OrderedDict[str, List[str]]" = OrderedDict()  # block_id -> param names
        self.block_module: Dict[str, str] = {}  # block_id -> module name for LOCS hooks
        self._chunk_bounds: Dict[str, Tuple[int, int]] = {}

        leaves = _leaf_modules_with_params(model)
        if scheme == "layer":
            for mname, mod in leaves:
                bid = f"blk_{mname}"
                self.blocks[bid] = [f"{mname}.{pn}" for pn, _ in mod.named_parameters(recurse=False)]
                self.block_module[bid] = mname
        elif scheme == "layer_group":
            k = max(1, min(n_groups, len(leaves)))
            per = -(-len(leaves) // k)  # ceil division
            for g in range(k):
                chunk = leaves[g * per : (g + 1) * per]
                if not chunk:
                    continue
                bid = f"blk_g{g}"
                names: List[str] = []
                for mname, mod in chunk:
                    names += [f"{mname}.{pn}" for pn, _ in mod.named_parameters(recurse=False)]
                self.blocks[bid] = names
                # representation module = last module of the group
                self.block_module[bid] = chunk[-1][0]
        elif scheme == "chunk":
            total = sum(int(torch.tensor(s).prod()) for s in self.param_shapes.values())
            k = max(1, n_groups)
            per = -(-total // k)
            for g in range(k):
                lo, hi = g * per, min((g + 1) * per, total)
                if lo >= hi:
                    continue
                bid = f"blk_c{g}"
                self.blocks[bid] = list(self.param_shapes.keys())  # informational
                self._chunk_bounds[bid] = (lo, hi)
                self.block_module[bid] = ""  # no aligned module -> LOCS uses logits
        else:
            raise KeyError(f"Unknown block scheme '{scheme}'")

    # ------------------------------------------------------------------
    @property
    def block_ids(self) -> List[str]:
        return list(self.blocks.keys()) if self.scheme != "chunk" else list(self._chunk_bounds.keys())

    def _full_vector(self, state: StateDict) -> torch.Tensor:
        return torch.cat([state[n].reshape(-1) for n in self.param_shapes])

    def split(self, state: StateDict) -> "OrderedDict[str, torch.Tensor]":
        """Eq. 7 — partition a state-dict delta into flat per-block vectors."""
        out: "OrderedDict[str, torch.Tensor]" = OrderedDict()
        if self.scheme == "chunk":
            v = self._full_vector(state)
            for bid, (lo, hi) in self._chunk_bounds.items():
                out[bid] = v[lo:hi].clone()
            return out
        for bid, names in self.blocks.items():
            out[bid] = torch.cat([state[n].reshape(-1) for n in names])
        return out

    def merge(self, block_vecs: Dict[str, torch.Tensor]) -> StateDict:
        """Inverse of :meth:`split` (missing blocks are treated as zero)."""
        if self.scheme == "chunk":
            total = sum(int(torch.tensor(s).prod()) for s in self.param_shapes.values())
            v = torch.zeros(total)
            for bid, (lo, hi) in self._chunk_bounds.items():
                if bid in block_vecs:
                    v[lo:hi] = block_vecs[bid]
            out: StateDict = {}
            off = 0
            for n, shape in self.param_shapes.items():
                num = int(torch.tensor(shape).prod())
                out[n] = v[off : off + num].reshape(shape).clone()
                off += num
            return out
        out = {n: torch.zeros(s) for n, s in self.param_shapes.items()}
        for bid, names in self.blocks.items():
            if bid not in block_vecs:
                continue
            vec, off = block_vecs[bid], 0
            for n in names:
                num = int(torch.tensor(self.param_shapes[n]).prod())
                out[n] = vec[off : off + num].reshape(self.param_shapes[n]).clone()
                off += num
        return out
