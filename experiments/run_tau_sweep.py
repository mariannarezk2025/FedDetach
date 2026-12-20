"""Routing-threshold (tau) sensitivity on DataSense with five clients.

Runs main.py once per (tau, training seed) with the DataSense
5-client configuration in configs/datasense.yaml, then writes one CSV row per tau with the mean and
standard deviation over seeds of every column in the tau table.

Run from the FedDetach directory:

    python experiments/run_tau_sweep.py --data-path datasets/datasense

    # include the default-tau runs made by experiments/run_matrix.py
    python experiments/run_tau_sweep.py --data-path datasets/datasense --baseline-dir results

    # only rebuild the CSV from finished runs
    python experiments/run_tau_sweep.py --aggregate-only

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
DEFAULT_TAUS = [0.05, 0.10, 0.20, 0.25]  # around the default tau = 0.15 (Table 12)
DEFAULT_SEEDS = [7, 21, 42, 84, 123]

# (CSV column, key in results.json["paper_metrics"], scale)
METRICS = [
    ("shared_pct", "shared_ratio", 100.0),
    ("accuracy_pct", "accuracy", 100.0),
    ("retained_acc_pct", "retain_accuracy", 100.0),
    ("macro_f1", "macro_f1", 1.0),
    ("js_distance", "prediction_js_distance_to_retrain", 1.0),
    ("audit_pct", "audit_rate", 100.0),
    ("router_seconds", "server_routing_seconds", 1.0),
]


def run_name(tau: float, seed: int) -> str:
    return f"datasense_n5_tau{tau:.2f}_seed{seed}"


def retrain_checkpoint(args: argparse.Namespace, seed: int) -> Path:
    """theta_retrain.pt of the baseline run with the same training seed."""
    for res in sorted(args.baseline_dir.glob("*/config.yaml")):
        cfg = yaml.safe_load(res.read_text(encoding="utf-8"))
        if (
            cfg["dataset"]["name"] == "datasense"
            and cfg["federation"]["n_clients"] == 5
            and cfg.get("training_seed", cfg["seed"]) == seed
            and (res.parent / "theta_retrain.pt").exists()
        ):
            return res.parent / "theta_retrain.pt"
    raise FileNotFoundError(f"No DataSense 5-client baseline run for seed {seed} in {args.baseline_dir}")


def run_one(args: argparse.Namespace, tau: float, seed: int) -> str:
    name = run_name(tau, seed)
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
        "--set", f"router.tau={tau}",
    ]
    if args.reuse_retrain:
        cmd.append(f"unlearning.retrain_checkpoint={retrain_checkpoint(args, seed)}")
    # Share the CPU cores between parallel runs instead of oversubscribing them.
    threads = str(max(1, (os.cpu_count() or 1) // args.jobs))
    env = {**os.environ, "OMP_NUM_THREADS": threads, "MKL_NUM_THREADS": threads}
    with (out / "console.log").open("w", encoding="utf-8") as log:
        code = subprocess.call(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
    return f"{'done ' if code == 0 else 'FAIL '} {name} (exit {code}, log: {out / 'console.log'})"


def collect(dirs: list[Path]) -> list[dict]:
    """Read every finished DataSense 5-client run under the given directories."""
    rows = []
    for base in dirs:
        for res in sorted(base.glob("*/results.json")):
            cfg_path = res.parent / "config.yaml"
            if not cfg_path.exists():
                continue
            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            if cfg["dataset"]["name"] != "datasense" or cfg["federation"]["n_clients"] != 5:
                continue
            pm = json.loads(res.read_text(encoding="utf-8"))["paper_metrics"]
            row = {
                "tau": round(float(cfg["router"]["tau"]), 4),
                "seed": cfg.get("training_seed", cfg["seed"]),
                "run": str(res.parent),
            }
            for col, key, scale in METRICS:
                row[col] = float(pm[key]) * scale
            rows.append(row)
    return rows


def aggregate(args: argparse.Namespace) -> None:
    dirs = [args.output_dir] + ([args.baseline_dir] if args.baseline_dir else [])
    rows = collect(dirs)
    if not rows:
        print("No finished runs found.")
        return

    # One row per (tau, seed); a seed found in both directories counts once.
    unique = {}
    for r in rows:
        unique.setdefault((r["tau"], r["seed"]), r)
    rows = sorted(unique.values(), key=lambda r: (r["tau"], r["seed"]))

    per_seed = args.output_dir / "tau_sweep_per_seed.csv"
    with per_seed.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["tau", "seed"] + [m[0] for m in METRICS] + ["run"])
        w.writeheader()
        w.writerows(rows)

    summary = args.output_dir / "tau_sweep_summary.csv"
    default_tau = round(float(yaml.safe_load(args.config.read_text(encoding="utf-8"))["router"]["tau"]), 4)
    fields = ["tau", "is_default", "n_seeds", "seeds"]
    for col, _, _ in METRICS:
        fields += [f"{col}_mean", f"{col}_std"]
    with summary.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for tau in sorted({r["tau"] for r in rows}):
            group = [r for r in rows if r["tau"] == tau]
            out = {
                "tau": tau,
                "is_default": int(tau == default_tau),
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
    ap.add_argument("--output-dir", type=Path, default=ROOT / "results" / "tau_sweep_datasense_n5")
    ap.add_argument("--taus", type=float, nargs="+", default=DEFAULT_TAUS)
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--jobs", type=int, default=1, help="runs executed in parallel")
    ap.add_argument("--baseline-dir", type=Path,
                    help="extra directory of finished runs to include in the CSV (e.g. the default-tau runs)")
    ap.add_argument("--reuse-retrain", action="store_true",
                    help="load each seed's retrained reference model from --baseline-dir instead of retraining")
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()
    args.config = args.config.resolve()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if not args.aggregate_only:
        args.data_path = args.data_path.resolve()
        if args.reuse_retrain and args.baseline_dir is None:
            ap.error("--reuse-retrain needs --baseline-dir")
        if args.baseline_dir:
            args.baseline_dir = args.baseline_dir.resolve()
        jobs = [(t, s) for t in args.taus for s in args.seeds]
        print(f"{len(jobs)} runs, {args.jobs} at a time -> {args.output_dir}")
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for msg in pool.map(lambda job: run_one(args, *job), jobs):
                print(msg, flush=True)

    aggregate(args)


if __name__ == "__main__":
    main()
