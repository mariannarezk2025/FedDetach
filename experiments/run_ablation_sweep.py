"""Ablation of the routing components on DataSense with five clients.

Each variant removes one component from the paper's DataSense 5-client
default in configs/datasense.yaml (S = R * [alpha*A + (1-alpha)*U], S* = I * S):

    no_agreement   alpha = 0          (score uses usefulness only)
    no_usefulness  alpha = 1          (score uses agreement only)
    no_redundancy  R fixed to 1
    no_locs        I fixed to 1 and no LOCS training penalty (lambda_s = 0)
    random         each block is shared at random with the full model's
                   mean shared ratio (--random-shared-prob, or measured from
                   the full-model runs in --baseline-dir)

Run from the FedDetach directory:

    python experiments/run_ablation_sweep.py --data-path datasets/datasense \\
        --baseline-dir results --jobs 3

    # only rebuild the CSV from finished runs
    python experiments/run_ablation_sweep.py --aggregate-only --baseline-dir results

--baseline-dir holds the full-model runs made by experiments/run_matrix.py
(results/datasense_n5_seed*).

Finished runs (those with a results.json) are skipped, so the sweep can be
stopped and restarted.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "datasense.yaml"
DEFAULT_DATA_PATH = ROOT / "datasets" / "datasense"
DEFAULT_SEEDS = [7, 21, 42, 84, 123]

VARIANTS = {
    "no_agreement": ["router.alpha=0.0"],
    "no_usefulness": ["router.alpha=1.0"],
    "no_redundancy": ["router.ablation=no_redundancy"],
    "no_locs": ["router.ablation=no_locs", "router.lambda_s=0.0"],
    "random": ["router.ablation=random"],  # random_shared_prob is added in run_one
}
LABELS = {
    "full": "Full FedDetach",
    "no_agreement": "w/o Agreement",
    "no_usefulness": "w/o Usefulness",
    "no_redundancy": "w/o Redundancy",
    "no_locs": "w/o LOCS",
    "random": "Random Routing",
}

# (CSV column, key in results.json["paper_metrics"], scale)
METRICS = [
    ("accuracy_pct", "accuracy", 100.0),
    ("macro_f1", "macro_f1", 1.0),
    ("retained_acc_pct", "retain_accuracy", 100.0),
    ("js_distance", "prediction_js_distance_to_retrain", 1.0),
    ("shared_pct", "shared_ratio", 100.0),
]


def is_baseline_run(cfg: dict) -> bool:
    return cfg["dataset"]["name"] == "datasense" and cfg["federation"]["n_clients"] == 5


def retrain_checkpoint(args: argparse.Namespace, seed: int) -> Path:
    """theta_retrain.pt of the baseline run with the same training seed."""
    for res in sorted(args.baseline_dir.glob("*/config.yaml")):
        cfg = yaml.safe_load(res.read_text(encoding="utf-8"))
        if (
            is_baseline_run(cfg)
            and cfg.get("training_seed", cfg["seed"]) == seed
            and (res.parent / "theta_retrain.pt").exists()
        ):
            return res.parent / "theta_retrain.pt"
    raise FileNotFoundError(f"No DataSense 5-client baseline run for seed {seed} in {args.baseline_dir}")


def full_model_shared_ratio(args: argparse.Namespace, base_cfg: dict) -> float:
    """Mean shared ratio of the full-model runs in --baseline-dir."""
    ratios = []
    for res in sorted(args.baseline_dir.glob("*/results.json")):
        cfg_path = res.parent / "config.yaml"
        if not cfg_path.exists():
            continue
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if is_baseline_run(cfg) and variant_of(cfg, base_cfg) == "full":
            ratios.append(float(json.loads(res.read_text(encoding="utf-8"))["paper_metrics"]["shared_ratio"]))
    if not ratios:
        raise FileNotFoundError(
            f"No full-model DataSense 5-client runs in {args.baseline_dir}; "
            "pass --random-shared-prob explicitly"
        )
    return statistics.mean(ratios)


def run_one(args: argparse.Namespace, variant: str, seed: int) -> str:
    name = f"datasense_n5_{variant}_seed{seed}"
    out = args.output_dir / name
    if (out / "results.json").exists():
        return f"skip  {name} (already finished)"
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, str(ROOT / "main.py"),
        "--config", str(args.config),
        "--data-path", str(args.data_path),
        "--output-dir", str(args.output_dir),
        "--run-name", name,
        "--seed", str(seed),
        "--set", *VARIANTS[variant],
        *([f"router.random_shared_prob={args.random_shared_prob}"] if variant == "random" else []),
    ]
    if args.reuse_retrain:
        cmd.append(f"unlearning.retrain_checkpoint={retrain_checkpoint(args, seed)}")
    # Share the CPU cores between parallel runs instead of oversubscribing them.
    threads = str(max(1, (os.cpu_count() or 1) // args.jobs))
    env = {**os.environ, "OMP_NUM_THREADS": threads, "MKL_NUM_THREADS": threads}
    with (out / "console.log").open("w", encoding="utf-8") as log:
        code = subprocess.call(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
    return f"{'done ' if code == 0 else 'FAIL '} {name} (exit {code}, log: {out / 'console.log'})"


def variant_of(cfg: dict, base_cfg: dict) -> str | None:
    """Name the variant a finished run belongs to, or None if it is unrelated."""
    r, b = cfg["router"], base_cfg["router"]
    if any(float(r[key]) != float(b[key]) for key in ("tau", "T_R", "delta")):
        return None
    if cfg["blocks"]["n_groups"] != base_cfg["blocks"]["n_groups"]:
        return None
    ablation = r.get("ablation", "none")
    if ablation != "none":
        return ablation
    if float(r["alpha"]) == 0.0:
        return "no_agreement"
    if float(r["alpha"]) == 1.0:
        return "no_usefulness"
    if float(r["alpha"]) == float(b["alpha"]) and float(r["lambda_s"]) == float(b["lambda_s"]):
        return "full"
    return None


def aggregate(args: argparse.Namespace, base_cfg: dict) -> None:
    dirs = [args.output_dir] + ([args.baseline_dir] if args.baseline_dir else [])
    unique = {}
    for base in dirs:
        for res in sorted(base.glob("*/results.json")):
            cfg_path = res.parent / "config.yaml"
            if not cfg_path.exists():
                continue
            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            if not is_baseline_run(cfg):
                continue
            variant = variant_of(cfg, base_cfg)
            if variant is None:
                continue
            pm = json.loads(res.read_text(encoding="utf-8"))["paper_metrics"]
            row = {"variant": variant, "seed": cfg.get("training_seed", cfg["seed"]), "run": str(res.parent)}
            for col, key, scale in METRICS:
                row[col] = float(pm[key]) * scale
            unique.setdefault((variant, row["seed"]), row)
    if not unique:
        print("No finished runs found.")
        return
    order = list(LABELS)
    rows = sorted(unique.values(), key=lambda r: (order.index(r["variant"]), r["seed"]))

    per_seed = args.output_dir / "ablation_per_seed.csv"
    with per_seed.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "seed"] + [m[0] for m in METRICS] + ["run"])
        w.writeheader()
        w.writerows(rows)

    summary = args.output_dir / "ablation_summary.csv"
    fields = ["variant", "configuration", "n_seeds", "seeds"]
    for col, _, _ in METRICS:
        fields += [f"{col}_mean", f"{col}_std"]
    with summary.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for variant in order:
            group = [r for r in rows if r["variant"] == variant]
            if not group:
                continue
            out = {
                "variant": variant,
                "configuration": LABELS[variant],
                "n_seeds": len(group),
                "seeds": " ".join(str(r["seed"]) for r in group),
            }
            for col, _, _ in METRICS:
                vals = [r[col] for r in group]
                out[f"{col}_mean"] = round(statistics.mean(vals), 4)
                out[f"{col}_std"] = round(statistics.stdev(vals), 4) if len(vals) > 1 else ""
            w.writerow(out)
    print(f"Wrote {summary}\nWrote {per_seed}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH,
                    help="DataSense extraction directory (attack/benign *_10sec.csv) or a CSV file")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--output-dir", type=Path, default=ROOT / "results" / "ablation_datasense_n5")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--jobs", type=int, default=1, help="runs executed in parallel")
    ap.add_argument("--baseline-dir", type=Path,
                    help="directory of the full-model runs (the 'Full FedDetach' row)")
    ap.add_argument("--reuse-retrain", action="store_true",
                    help="load each seed's retrained reference model from --baseline-dir instead of retraining")
    ap.add_argument("--random-shared-prob", type=float,
                    help="share probability of the random variant "
                         "(default: mean shared ratio of the full runs in --baseline-dir)")
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()
    args.config = args.config.resolve()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.baseline_dir:
        args.baseline_dir = args.baseline_dir.resolve()
    base_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    if not args.aggregate_only:
        if args.reuse_retrain and args.baseline_dir is None:
            ap.error("--reuse-retrain needs --baseline-dir")
        args.data_path = args.data_path.resolve()
        if "random" in args.variants and args.random_shared_prob is None:
            if args.baseline_dir is None:
                ap.error("the random variant needs --random-shared-prob or --baseline-dir")
            args.random_shared_prob = round(full_model_shared_ratio(args, base_cfg), 4)
            print(f"random variant: share probability {args.random_shared_prob}")
        jobs = [(v, s) for v in args.variants for s in args.seeds]
        print(f"{len(jobs)} runs, {args.jobs} at a time -> {args.output_dir}")
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for msg in pool.map(lambda job: run_one(args, *job), jobs):
                print(msg, flush=True)

    aggregate(args, base_cfg)


if __name__ == "__main__":
    main()
