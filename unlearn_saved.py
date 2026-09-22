"""Execute structural client unlearning from persisted training artifacts.

Example:
    python unlearn_saved.py --run-dir results/<run-name> --client-id 0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from federated.block_partition import BlockPartitioner
from models.mlp import build_model
from unlearning.erasable_memory import ErasableMemory
from unlearning.structural_detachment import structural_detach


def main() -> None:
    ap = argparse.ArgumentParser(description="Unlearn a client from a saved routed model")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--client-id", type=int, required=True)
    ap.add_argument("--mode", choices=["delete", "deactivate"], default="delete")
    ap.add_argument("--output", type=Path, default=None, help="output model path")
    args = ap.parse_args()

    run_dir = args.run_dir.expanduser()
    with (run_dir / "config.yaml").open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    theta_s = torch.load(
        run_dir / "theta_s.pt", map_location="cpu", weights_only=True
    )
    memory_state = torch.load(
        run_dir / "erasable_memory.pt",
        map_location="cpu", weights_only=True,
    )

    weight_tensors = [v for name, v in theta_s.items() if name.endswith("weight")]
    if not weight_tensors:
        raise ValueError("Cannot infer model dimensions from theta_s.pt")
    input_dim = int(weight_tensors[0].shape[1])
    n_classes = int(weight_tensors[-1].shape[0])
    model = build_model(cfg, input_dim, n_classes)
    partitioner = BlockPartitioner(
        model, cfg["blocks"]["scheme"], cfg["blocks"]["n_groups"]
    )
    memory = ErasableMemory(partitioner)
    memory.load_state_dict(memory_state)
    if memory.get(args.client_id) is None:
        raise KeyError(f"Client {args.client_id} has no stored erasable memory")

    theta_unlearned, seconds = structural_detach(
        theta_s, memory, args.client_id, mode=args.mode
    )
    output = args.output or (
        run_dir / f"theta_unlearned_client_{args.client_id}.pt"
    )
    torch.save(theta_unlearned, output)
    memory_output = (
        run_dir / f"erasable_memory_after_client_{args.client_id}.pt"
    )
    torch.save(memory.state_dict(), memory_output)
    summary = {
        "client_id": args.client_id,
        "mode": args.mode,
        "unlearning_seconds": seconds,
        "model_output": str(output),
        "memory_output": str(memory_output),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
