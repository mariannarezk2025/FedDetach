"""Backfill expanded evaluation metrics from saved experiment checkpoints."""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np
import torch
import yaml

from data.partition import build_partitions
from data.registry import get_dataset
from evaluation.metrics import classification_report
from models.mlp import build_model
from unlearning.verification import js_distance, js_divergence, membership_inference_auc


def _routing_summary(path: str) -> dict:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    mean = lambda key: float(np.mean([float(r[key]) for r in rows]))
    shared = sum(r["routing_decision"] == "shared" for r in rows)
    audited = sum(
        r["redundancy_refreshed"].lower() == "true"
        or r["locs_refreshed"].lower() == "true"
        for r in rows
    )
    n = len(rows)
    return {
        "shared_ratio": shared / n,
        "erasable_ratio": (n - shared) / n,
        "audit_rate": audited / n,
        "agreement_score_mean": mean("agreement_score"),
        "usefulness_score_mean": mean("usefulness_score"),
        "redundancy_score_mean": mean("redundancy_score"),
        "locs_stability_mean": mean("locs_score"),
    }


def backfill(run_dir: str) -> None:
    with open(os.path.join(run_dir, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    with open(os.path.join(run_dir, "results.json")) as f:
        results = json.load(f)

    X, y, class_names = get_dataset(cfg)
    parts = build_partitions(cfg, y)
    X_t, y_t = torch.from_numpy(X), torch.from_numpy(y.copy())
    X_test, y_test = X_t[parts["test"]], y_t[parts["test"]]
    fc = cfg["unlearning"]["forget_client"]
    forget_idx = parts["clients"][fc]
    retained_idx = np.concatenate([p for c, p in enumerate(parts["clients"]) if c != fc])
    Xf, yf = X_t[forget_idx], y_t[forget_idx]
    Xr, yr = X_t[retained_idx], y_t[retained_idx]

    model = build_model(cfg, X.shape[1], len(class_names))
    load = lambda name: torch.load(os.path.join(run_dir, name), map_location="cpu", weights_only=True)
    before, after = load("theta_eff.pt"), load("theta_unlearned.pt")
    report_after = classification_report(model, after, X_test, y_test, class_names)
    report_retained = classification_report(model, after, Xr, yr, class_names)
    results["global_before_unlearning"] = classification_report(model, before, X_test, y_test, class_names)
    results["global_after_unlearning"] = report_after
    results["retained_data_after_unlearning"] = report_retained
    results["forgotten_client_before"] = classification_report(model, before, Xf, yf, class_names)
    results["forgotten_client_after"] = classification_report(model, after, Xf, yf, class_names)
    mia_before = membership_inference_auc(model, before, Xf, yf, X_test, y_test)
    mia_after = membership_inference_auc(model, after, Xf, yf, X_test, y_test)
    results["mia_auc_before_unlearning"] = mia_before
    results["mia_auc_after_unlearning"] = mia_after

    retrain_path = os.path.join(run_dir, "theta_retrain.pt")
    if os.path.exists(retrain_path):
        retrain = load("theta_retrain.pt")
        results["retrain_global"] = classification_report(model, retrain, X_test, y_test, class_names)
        results["js_divergence_vs_retrain"] = js_divergence(model, after, retrain, X_test)
        results["js_distance_vs_retrain"] = js_distance(model, after, retrain, X_test)
        results["retrain_forgotten_client"] = classification_report(model, retrain, Xf, yf, class_names)
        results["mia_auc_retrain"] = membership_inference_auc(
            model, retrain, Xf, yf, X_test, y_test
        )

    results.update(_routing_summary(os.path.join(run_dir, "routing_log.csv")))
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
        "unlearning_seconds": results.get("unlearning_seconds"),
        "retraining_seconds": results.get("retrain_seconds"),
        "speedup_vs_retrain": results.get("unlearning_speedup_vs_retrain"),
        "server_computation_overhead_seconds": results.get("server_routing_seconds"),
        "communication_bytes": results.get("communication_bytes"),
        "erasable_memory_bytes": results.get("erasable_memory_bytes_total"),
        "shared_ratio": results.get("shared_ratio"),
        "erasable_ratio": results.get("erasable_ratio"),
        "average_locs_stability": results.get("locs_stability_mean"),
        "audit_rate": results.get("audit_rate"),
        "agreement_score_mean": results.get("agreement_score_mean"),
        "usefulness_score_mean": results.get("usefulness_score_mean"),
        "redundancy_score_mean": results.get("redundancy_score_mean"),
        "locs_score_mean": results.get("locs_stability_mean"),
    }
    with open(os.path.join(run_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(run_dir, json.dumps(results["paper_metrics"], indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    args = ap.parse_args()
    for run_dir in args.run_dirs:
        backfill(run_dir)
