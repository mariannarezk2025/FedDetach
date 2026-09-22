"""Validate and aggregate repeated experiment runs for paper tables.

Example:
    python -m experiments.aggregate_runs \
        --output-dir results/datasense_n5_summary \
        results/datasense_n5_seed42 results/datasense_n5_seed7
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import statistics
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Sequence

import yaml

from evaluation.metrics import benign_class_index


@dataclass(frozen=True)
class MetricSpec:
    key: str
    label: str
    path: str
    scale: float = 1.0
    unit: str = ""
    digits: int = 4
    required: bool = True
    needs_benign: bool = False


METRICS: Sequence[MetricSpec] = (
    MetricSpec("before_accuracy", "Before-unlearning accuracy", "global_before_unlearning.accuracy", 100.0, "%", 2),
    MetricSpec("before_macro_f1", "Before-unlearning Macro-F1", "global_before_unlearning.f1_macro"),
    MetricSpec("after_accuracy", "After-unlearning accuracy", "paper_metrics.accuracy", 100.0, "%", 2),
    MetricSpec("attack_precision", "Attack precision", "paper_metrics.precision_attack", 100.0, "%", 2, needs_benign=True),
    MetricSpec("attack_recall", "Attack recall", "paper_metrics.recall_attack", 100.0, "%", 2, needs_benign=True),
    MetricSpec("after_macro_f1", "After-unlearning Macro-F1", "paper_metrics.macro_f1"),
    MetricSpec("mcc", "MCC", "paper_metrics.mcc"),
    MetricSpec("fpr", "False-positive rate", "paper_metrics.fpr", 100.0, "%", 2, needs_benign=True),
    MetricSpec("retain_accuracy", "Retain accuracy", "paper_metrics.retain_accuracy", 100.0, "%", 2),
    MetricSpec("retrain_accuracy", "Retrain accuracy", "retrain_global.accuracy", 100.0, "%", 2),
    MetricSpec("retrain_macro_f1", "Retrain Macro-F1", "retrain_global.f1_macro"),
    MetricSpec("prediction_js", "Prediction JS distance", "paper_metrics.prediction_js_distance_to_retrain"),
    MetricSpec("mia_auc_before", "MIA AUC before", "paper_metrics.mia_auc_before"),
    MetricSpec("mia_auc_after", "MIA AUC after", "paper_metrics.mia_auc_after"),
    MetricSpec("mia_auc_retrain", "MIA AUC retrain", "paper_metrics.mia_auc_retrain"),
    MetricSpec("unlearning_seconds", "Unlearning time", "paper_metrics.unlearning_seconds", 1.0, "s", 6),
    MetricSpec("retraining_seconds", "Retraining time", "paper_metrics.retraining_seconds", 1.0, "s", 2),
    MetricSpec("speedup", "Speedup versus retraining", "paper_metrics.speedup_vs_retrain", 1.0, "x", 0),
    MetricSpec("server_overhead_seconds", "Total server overhead", "paper_metrics.server_computation_overhead_seconds", 1.0, "s", 2),
    MetricSpec("routing_seconds", "Router computation", "paper_metrics.server_routing_seconds", 1.0, "s", 2),
    MetricSpec("deletion_validation_seconds", "Deletion validation", "paper_metrics.deletion_validation_seconds", 1.0, "s", 2),
    MetricSpec("communication_mib", "Communication", "paper_metrics.communication_bytes", 1.0 / 1048576.0, "MiB", 2),
    MetricSpec("erasable_memory_mib", "Erasable memory", "paper_metrics.erasable_memory_bytes", 1.0 / 1048576.0, "MiB", 2),
    MetricSpec("shared_ratio", "Shared ratio", "paper_metrics.shared_ratio", 100.0, "%", 2),
    MetricSpec("erasable_ratio", "Erasable ratio", "paper_metrics.erasable_ratio", 100.0, "%", 2),
    MetricSpec("locs_stability", "Average LOCS stability", "paper_metrics.average_locs_stability"),
    MetricSpec("locs_penalty", "Mean LOCS penalty", "locs_penalty_mean", 1.0, "", 6, False),
    MetricSpec("task_loss", "Mean task loss", "task_loss_mean", 1.0, "", 6, False),
    MetricSpec("total_loss", "Mean total loss", "total_loss_mean", 1.0, "", 6, False),
    MetricSpec(
        "weighted_locs_regularization", "Mean weighted LOCS regularization",
        "weighted_locs_regularization_mean", 1.0, "", 6, False,
    ),
    MetricSpec(
        "locs_gradient_norm", "Mean weighted LOCS gradient norm",
        "locs_gradient_norm_mean", 1.0, "", 6, False,
    ),
    MetricSpec(
        "locs_gradient_nonzero_rounds", "Rounds with non-zero LOCS gradient",
        "locs_gradient_nonzero_rounds", 1.0, "", 1, False,
    ),
    MetricSpec("audit_rate", "Audit rate", "paper_metrics.audit_rate", 100.0, "%", 2),
    MetricSpec("agreement", "Agreement score", "paper_metrics.agreement_score_mean"),
    MetricSpec("usefulness", "Usefulness score", "paper_metrics.usefulness_score_mean"),
    MetricSpec("redundancy", "Redundancy score", "paper_metrics.redundancy_score_mean"),
    MetricSpec("best_round", "Selected round", "best_round", 1.0, "", 1),
    MetricSpec("reference_pre_f1", "Reference intact Macro-F1", "best_validation_score"),
    MetricSpec("reference_after_f1", "Reference detached Macro-F1", "best_deletion_validation_score"),
    MetricSpec("reference_drop", "Reference deletion drop", "best_deletion_validation_drop"),
)


def nested_value(mapping: Dict[str, Any], path: str) -> Any:
    value: Any = mapping
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            raise KeyError(f"Missing result field '{path}'")
        value = value[key]
    if value is None:
        raise ValueError(f"Result field '{path}' is null; run the full baseline")
    return value


def normalized_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Remove only fields expected to vary between repeated seeds."""
    normalized = copy.deepcopy(config)
    for key in ("seed", "training_seed", "output_dir"):
        normalized.pop(key, None)
    federation = normalized.get("federation", {})
    federation.pop("resolved_class_weights", None)
    federation.get("partition", {}).pop("seed", None)
    return normalized


def summarize_values(values: Iterable[float]) -> Dict[str, float]:
    values = list(values)
    if len(values) < 2:
        raise ValueError("At least two runs are required for sample standard deviation")
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values),
        "min": min(values),
        "max": max(values),
    }


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def portable_run_dir(run_dir: str) -> str:
    """Record a run directory relative to the repository root, using '/' separators."""
    absolute = os.path.abspath(run_dir)
    try:
        relative = os.path.relpath(absolute, REPO_ROOT)
    except ValueError:  # different Windows drive: no relative form exists
        return absolute
    return relative.replace(os.sep, "/")


def load_runs(run_dirs: Sequence[str], allow_unsafe: bool = False) -> List[Dict[str, Any]]:
    loaded: List[Dict[str, Any]] = []
    signatures = set()
    seeds = set()
    for run_dir in run_dirs:
        with open(os.path.join(run_dir, "results.json"), encoding="utf-8") as handle:
            results = json.load(handle)
        with open(os.path.join(run_dir, "config.yaml"), encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        seed = int(config.get("training_seed", config["seed"]))
        if seed in seeds:
            raise ValueError(f"Duplicate training seed {seed}")
        seeds.add(seed)
        if not allow_unsafe and results.get("best_deletion_safe") is not True:
            raise ValueError(f"Run '{run_dir}' did not select a deletion-safe checkpoint")
        signature_json = json.dumps(normalized_config(config), sort_keys=True, separators=(",", ":"))
        signatures.add(hashlib.sha256(signature_json.encode("utf-8")).hexdigest())
        # Older results lack class_names; assume a benign class, keeping them strict.
        has_benign = benign_class_index(results.get("class_names") or ["benign"]) is not None
        row: Dict[str, Any] = {
            "seed": seed,
            "run_dir": portable_run_dir(run_dir),
            "deletion_safe": bool(results.get("best_deletion_safe")),
        }
        for spec in METRICS:
            try:
                row[spec.key] = float(nested_value(results, spec.path)) * spec.scale
            except (KeyError, ValueError):
                if spec.required and (has_benign or not spec.needs_benign):
                    raise
                row[spec.key] = None
        loaded.append(row)
    if len(signatures) != 1:
        raise ValueError(
            "Run configurations differ beyond seed and reference-derived class weights"
        )
    return sorted(loaded, key=lambda row: row["seed"])


def aggregate(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    summary = []
    for spec in METRICS:
        values = [row[spec.key] for row in rows]
        present = [value is not None for value in values]
        if not any(present):
            continue
        if not all(present):
            raise ValueError(
                f"Optional metric '{spec.path}' is present in only some runs"
            )
        stats = summarize_values(float(value) for value in values)
        summary.append({
            "metric": spec.key,
            "label": spec.label,
            "unit": spec.unit,
            "digits": spec.digits,
            **stats,
        })
    return summary


def write_outputs(output_dir: str, rows: Sequence[Dict[str, Any]], summary: Sequence[Dict[str, Any]]) -> None:
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "per_seed.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(output_dir, "summary.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)
    payload = {"seeds": [row["seed"] for row in rows], "runs": rows, "summary": summary}
    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    lines = [
        f"# {len(rows)}-run deletion-safe evaluation",
        "",
        f"Seeds: {', '.join(str(row['seed']) for row in rows)}",
        "",
        "| Metric | Mean +/- sample SD | Min | Max |",
        "|---|---:|---:|---:|",
    ]
    for item in summary:
        digits = int(item["digits"])
        unit = str(item["unit"])
        suffix = f" {unit}" if unit else ""
        lines.append(
            f"| {item['label']} | {item['mean']:.{digits}f} +/- "
            f"{item['std']:.{digits}f}{suffix} | {item['min']:.{digits}f} | "
            f"{item['max']:.{digits}f} |"
        )
    with open(os.path.join(output_dir, "summary.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate compatible full experiment runs")
    parser.add_argument("run_dirs", nargs="+", help="Run directories containing config.yaml and results.json")
    parser.add_argument("--output-dir", required=True, help="Directory for aggregate artifacts")
    parser.add_argument("--allow-unsafe", action="store_true", help="Include runs without a safe selected checkpoint")
    args = parser.parse_args()
    rows = load_runs(args.run_dirs, allow_unsafe=args.allow_unsafe)
    summary = aggregate(rows)
    write_outputs(args.output_dir, rows, summary)
    print(f"Aggregated {len(rows)} runs into {args.output_dir}")


if __name__ == "__main__":
    main()
