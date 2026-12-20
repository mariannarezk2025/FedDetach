"""End-to-end experiment driver.

    python main.py --config configs/default.yaml
    python main.py --config configs/default.yaml --set dataset.name=datasense

Pipeline: load dataset → non-IID partition (labels preserved) → Phase I
unlearning-ready federated training with the Knowledge Router → Phase II
structural detachment of the forget client → evaluation against the
retraining gold standard → JSON summary + CSV routing log + checkpoints.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from data.partition import build_partitions
from data.registry import DATASETS, get_dataset
from evaluation.metrics import classification_report
from experiments.paper_profile import paper_alignment_summary
from experiments.retrain_baseline import retrain_without
from federated.client import FederatedClient
from federated.server import FederatedServer
from models.mlp import build_model
from unlearning.structural_detachment import structural_detach
from unlearning.verification import (
    js_distance,
    js_divergence,
    membership_inference_auc,
    parameter_distance,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


RUN_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def apply_overrides(cfg: dict, pairs: list[str]) -> None:
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"Invalid --set value '{pair}'; expected dot.key=value")
        key, val = pair.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node[p]
        try:
            val = yaml.safe_load(val)
        except yaml.YAMLError:
            pass
        node[parts[-1]] = val


def _active_dataset_config(cfg: dict) -> dict:
    name = cfg["dataset"]["name"]
    try:
        return cfg["dataset"][name]
    except KeyError as exc:
        raise KeyError(f"Configuration has no dataset profile for '{name}'") from exc


def configure_runtime(cfg: dict, args: argparse.Namespace) -> None:
    """Apply explicit CLI/environment settings after generic --set overrides."""
    if args.dataset:
        cfg["dataset"]["name"] = args.dataset
    if args.seed is not None:
        cfg["seed"] = args.seed
        cfg["training_seed"] = args.seed
        cfg["federation"]["partition"]["seed"] = args.seed
    if args.clients is not None:
        if args.clients < 2:
            raise ValueError("FedDetach requires at least two clients for leave-one-out routing")
        cfg["federation"]["n_clients"] = args.clients

    data_path = args.data_path or os.getenv("FEDDETACH_DATA_PATH")
    if data_path:
        _active_dataset_config(cfg)["path"] = str(data_path)
    if args.max_rows is not None:
        if args.max_rows <= 0:
            raise ValueError("--max-rows must be positive")
        _active_dataset_config(cfg)["max_rows"] = args.max_rows

    output_dir = args.output_dir or os.getenv("FEDDETACH_OUTPUT_DIR")
    if output_dir:
        cfg["output_dir"] = str(output_dir)


def resolved_run_name(cfg: dict, requested: str | None) -> str:
    if requested is None:
        seed = cfg.get("training_seed", cfg["seed"])
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        requested = (
            f"{cfg['dataset']['name']}_n{cfg['federation']['n_clients']}_"
            f"seed{seed}_{stamp}"
        )
    if not RUN_NAME_RE.fullmatch(requested):
        raise ValueError(
            "Run name must contain only letters, digits, '.', '_' and '-', "
            "must start with a letter or digit, and cannot contain a path."
        )
    return requested


def dataset_summary(cfg: dict, X: np.ndarray, y: np.ndarray, class_names: list[str]) -> dict:
    profile = cfg["dataset"].get(cfg["dataset"]["name"], {})
    counts = np.bincount(y, minlength=len(class_names))
    expected = profile.get("expected_classes")
    matches_expected = (
        expected is None or set(map(str, expected)) == set(map(str, class_names))
    )
    return {
        "name": cfg["dataset"]["name"],
        "samples": int(len(y)),
        "features": int(X.shape[1]),
        "classes": int(len(class_names)),
        "class_names": class_names,
        "class_counts": {
            name: int(counts[index]) for index, name in enumerate(class_names)
        },
        "all_configured_rows_used": profile.get("max_rows") is None,
        "matches_expected_class_set": bool(matches_expected),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Removal-stable federated unlearning")
    ap.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    ap.add_argument("--set", nargs="*", default=[], help="dot.key=value overrides")
    ap.add_argument("--dataset", choices=sorted(DATASETS))
    ap.add_argument("--data-path", type=Path, help="CSV file or extracted dataset directory")
    ap.add_argument("--output-dir", type=Path, help="override the output root")
    ap.add_argument("--clients", type=int, help="number of federated clients")
    ap.add_argument("--seed", type=int, help="training and partition seed")
    ap.add_argument(
        "--max-rows", type=int,
        help="explicit development-only row cap; omit for full-data runs",
    )
    ap.add_argument(
        "--run-name", "--tag", dest="run_name",
        help="portable output subdirectory name (default: generated uniquely)",
    )
    ap.add_argument(
        "--validate-data", action="store_true",
        help="load and validate the dataset, write its summary, then exit",
    )
    args = ap.parse_args()

    with args.config.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    apply_overrides(cfg, args.set)
    configure_runtime(cfg, args)
    # Keep data partitioning reproducible while allowing independent repeats
    # of model initialization and training stochasticity.
    set_seed(cfg.get("training_seed", cfg["seed"]))

    run_name = resolved_run_name(cfg, args.run_name)
    out_dir = Path(cfg["output_dir"]).expanduser() / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    # ---------------- data ----------------
    X, y, class_names = get_dataset(cfg)
    data_info = dataset_summary(cfg, X, y, class_names)
    alignment = paper_alignment_summary(cfg, data_info)
    data_info["paper_alignment"] = alignment
    if alignment["deviations"]:
        print("Paper-profile deviations:")
        for issue in alignment["deviations"]:
            print(f"  - {issue}")
    with (out_dir / "dataset_summary.json").open("w", encoding="utf-8") as f:
        json.dump(data_info, f, indent=2)
    if args.validate_data:
        print(json.dumps(data_info, indent=2))
        print(f"\nDataset validation saved to: {out_dir / 'dataset_summary.json'}")
        return
    parts = build_partitions(cfg, y)
    X_t = torch.from_numpy(X)
    y_t = torch.from_numpy(y.copy())
    X_ref, y_ref = X_t[parts["ref"]], y_t[parts["ref"]]
    X_test, y_test = X_t[parts["test"]], y_t[parts["test"]]
    fed_cfg = cfg["federation"]
    if fed_cfg.get("class_balanced_loss", False):
        counts = np.bincount(y[parts["ref"]], minlength=len(class_names)).astype(np.float64)
        counts = np.maximum(counts, 1.0)
        power = float(fed_cfg.get("class_weight_power", 0.25))
        class_weights = (counts.mean() / counts) ** power
        cap = float(fed_cfg.get("class_weight_max", 3.0))
        class_weights = np.minimum(class_weights, cap)
        class_weights /= class_weights.mean()
        fed_cfg["resolved_class_weights"] = class_weights.astype(float).tolist()
        # Rewrite the frozen config with the resolved reference-derived weights.
        with (out_dir / "config.yaml").open("w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
    print(f"dataset={cfg['dataset']['name']} n={len(y)} d={X.shape[1]} classes={len(class_names)}")
    for cid, idx in enumerate(parts["clients"]):
        dist = np.bincount(y[idx], minlength=len(class_names))
        print(f"  client {cid}: n={len(idx)} label-dist={dist.tolist()}")

    clients = [
        FederatedClient(cid, X[idx], y[idx], cfg)
        for cid, idx in enumerate(parts["clients"])
    ]

    # ---------------- Phase I: training with Knowledge Router ----------------
    model = build_model(cfg, X.shape[1], len(class_names))
    model_init = copy.deepcopy(model)  # identical init for the retrain baseline
    server = FederatedServer(
        cfg, model, clients, X_ref, y_ref, use_router=True,
        log_path=str(out_dir / "routing_log.csv"),
    )
    server.train(X_test, y_test)

    theta_eff_before = server.theta_eff
    report_before = classification_report(model, theta_eff_before, X_test, y_test, class_names)
    torch.save(server.theta_s, out_dir / "theta_s.pt")
    torch.save(theta_eff_before, out_dir / "theta_eff.pt")
    # Persist attribution state before the in-run deletion so future valid
    # forget requests can be executed after a process restart.
    torch.save(server.memory.state_dict(), out_dir / "erasable_memory.pt")

    # ---------------- Phase II: structural unlearning ----------------
    fc = cfg["unlearning"]["forget_client"]
    if not 0 <= fc < len(clients):
        raise ValueError(
            f"forget_client={fc} is outside the configured client range "
            f"0..{len(clients) - 1}"
        )
    theta_unlearned, unlearn_seconds = structural_detach(
        server.theta_s, server.memory, fc, mode="delete"
    )  # Structural detachment, Eq. 32
    torch.save(theta_unlearned, out_dir / "theta_unlearned.pt")

    forget_idx = parts["clients"][fc]
    Xf, yf = X_t[forget_idx], y_t[forget_idx]
    retained_idx = np.concatenate([p for c, p in enumerate(parts["clients"]) if c != fc])
    Xr, yr = X_t[retained_idx], y_t[retained_idx]

    report_after = classification_report(model, theta_unlearned, X_test, y_test, class_names)
    report_retained = classification_report(model, theta_unlearned, Xr, yr, class_names)
    report_forget_before = classification_report(model, theta_eff_before, Xf, yf, class_names)
    report_forget_after = classification_report(model, theta_unlearned, Xf, yf, class_names)
    mia_before = membership_inference_auc(model, theta_eff_before, Xf, yf, X_test, y_test)
    mia_after = membership_inference_auc(model, theta_unlearned, Xf, yf, X_test, y_test)

    results = {
        "dataset_summary": data_info,
        "paper_alignment": alignment,
        "class_names": class_names,
        "global_before_unlearning": report_before,
        "global_after_unlearning": report_after,
        "retained_data_after_unlearning": report_retained,
        "forgotten_client_before": report_forget_before,
        "forgotten_client_after": report_forget_after,
        "mia_auc_before_unlearning": mia_before,
        "mia_auc_after_unlearning": mia_after,
        "unlearning_seconds": unlearn_seconds,
        "erasable_memory_bytes_total": server.memory.size_bytes(),
        "locs_penalty_mean": float(np.mean(server.locs_penalties)) if server.locs_penalties else 0.0,
        "task_loss_mean": float(np.mean(server.task_losses)) if server.task_losses else 0.0,
        "total_loss_mean": float(np.mean(server.total_losses)) if server.total_losses else 0.0,
        "weighted_locs_regularization_mean": (
            float(np.mean(server.weighted_locs_penalties))
            if server.weighted_locs_penalties else 0.0
        ),
        "locs_gradient_norm_mean": (
            float(np.mean(server.locs_gradient_norms))
            if server.locs_gradient_norms else 0.0
        ),
        "locs_gradient_nonzero_rounds": sum(
            gradient_norm > 0.0 for gradient_norm in server.locs_gradient_norms
        ),
        "round_training_history": server.round_training_history,
        "best_round": server.best_round,
        "best_validation_score": server.best_validation_score,
        "best_deletion_validation_score": server.best_deletion_validation_score,
        "best_deletion_validation_drop": server.best_deletion_validation_drop,
        "best_deletion_safe": server.best_deletion_safe,
        "best_deletion_client": server.best_deletion_client,
        "deletion_validation_history": server.deletion_validation_history,
        "rounds_executed": server.rounds_executed,
        **server.costs.summary(),
        **server.routing_summary(),
    }

    # ---------------- Retraining gold standard (baseline only) ----------------
    if cfg["unlearning"].get("run_retrain_baseline", True):
        # Retraining never uses the router, so router-only sweeps can reuse the
        # reference model of an earlier run with the same data, partition and
        # seed instead of recomputing it.
        retrain_checkpoint = cfg["unlearning"].get("retrain_checkpoint")
        if retrain_checkpoint:
            retrain_checkpoint = Path(retrain_checkpoint)
            theta_retrain = torch.load(retrain_checkpoint, map_location="cpu")
            source_results = retrain_checkpoint.parent / "results.json"
            retrain_seconds = (
                json.loads(source_results.read_text(encoding="utf-8"))["retrain_seconds"]
                if source_results.exists() else float("nan")
            )
            results["retrain_reused_from"] = str(retrain_checkpoint)
        else:
            t0 = time.perf_counter()
            theta_retrain = retrain_without(
                cfg, model_init, clients, fc, X_ref, y_ref, X_test, y_test
            )
            retrain_seconds = time.perf_counter() - t0
        torch.save(theta_retrain, out_dir / "theta_retrain.pt")
        results.update(
            {
                "retrain_seconds": retrain_seconds,
                "retrain_global": classification_report(model, theta_retrain, X_test, y_test, class_names),
                "retrain_forgotten_client": classification_report(model, theta_retrain, Xf, yf, class_names),
                # Behavioral discrepancy from the full-retraining reference.
                "js_divergence_vs_retrain": js_divergence(model, theta_unlearned, theta_retrain, X_test),
                "js_distance_vs_retrain": js_distance(model, theta_unlearned, theta_retrain, X_test),
                "parameter_distance_vs_retrain": parameter_distance(theta_unlearned, theta_retrain),
                "unlearning_speedup_vs_retrain": retrain_seconds / max(unlearn_seconds, 1e-9),
                "mia_auc_retrain": membership_inference_auc(
                    model, theta_retrain, Xf, yf, X_test, y_test
                ),
            }
        )

    # Compact block containing exactly the metrics used in paper tables.
    results["paper_metrics"] = {
        "accuracy": report_after["accuracy"],
        "precision_attack": report_after["attack_precision"],
        "recall_attack": report_after["attack_recall"],
        "macro_f1": report_after["f1_macro"],
        "mcc": report_after["matthews_corrcoef"],
        "fpr": report_after["false_positive_rate"],
        "retain_accuracy": report_retained["accuracy"],
        "prediction_js_distance_to_retrain": results.get("js_distance_vs_retrain"),
        "prediction_js_divergence_to_retrain": results.get("js_divergence_vs_retrain"),
        "mia_auc_before": mia_before,
        "mia_auc_after": mia_after,
        "mia_auc_retrain": results.get("mia_auc_retrain"),
        "unlearning_seconds": unlearn_seconds,
        "retraining_seconds": results.get("retrain_seconds"),
        "speedup_vs_retrain": results.get("unlearning_speedup_vs_retrain"),
        "server_computation_overhead_seconds": results["server_overhead_seconds"],
        "server_routing_seconds": results["server_routing_seconds"],
        "deletion_validation_seconds": results["deletion_validation_seconds"],
        "communication_bytes": results["communication_bytes"],
        "erasable_memory_bytes": results["erasable_memory_bytes_total"],
        "shared_ratio": results["shared_ratio"],
        "erasable_ratio": results["erasable_ratio"],
        "average_locs_stability": results["locs_stability_mean"],
        "audit_rate": results["audit_rate"],
        "agreement_score_mean": results["agreement_score_mean"],
        "usefulness_score_mean": results["usefulness_score_mean"],
        "redundancy_score_mean": results["redundancy_score_mean"],
        "locs_score_mean": results["locs_stability_mean"],
        "locs_penalty_mean": results["locs_penalty_mean"],
        "task_loss_mean": results["task_loss_mean"],
        "total_loss_mean": results["total_loss_mean"],
        "locs_gradient_norm_mean": results["locs_gradient_norm_mean"],
        "weighted_locs_regularization_mean": results["weighted_locs_regularization_mean"],
        "usefulness_calibration_mae": results.get("usefulness_calibration_mae", 0.0),
    }

    with (out_dir / "results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))
    print(
        f"\nSaved: {out_dir} "
        "(results.json, dataset_summary.json, routing_log.csv, checkpoints)"
    )


if __name__ == "__main__":
    main()
