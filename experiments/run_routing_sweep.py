"""Routing granularity (K) and selective auditing (T_R, delta) sensitivity on
DataSense with five clients.

Changes one parameter at a time away from the paper's DataSense 5-client
default in configs/datasense.yaml (K = blocks.n_groups = 4, T_R = 5,
delta = 0.05, tau = 0.15), runs
main.py for every seed, then writes one CSV row per setting with the mean and
standard deviation over seeds of every column in the routing table.

Run from the FedDetach directory:

    python experiments/run_routing_sweep.py --data-path datasets/datasense

    # include the default runs made by experiments/run_matrix.py
    python experiments/run_routing_sweep.py --data-path datasets/datasense --baseline-dir results

    # only rebuild the CSV from finished runs
    python experiments/run_routing_sweep.py --aggregate-only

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

# table label -> (config key, short name used in run directories)
PARAMS = {
    "K": ("blocks.n_groups", "K"),
    "T_R": ("router.T_R", "TR"),
    "delta": ("router.delta", "delta"),
}
DEFAULT_VALUES = {"K": [1, 2, 3, 6], "T_R": [3, 7], "delta": [0.03, 0.08]}  # Table 13

# (CSV column, key in results.json["paper_metrics"], scale)
METRICS = [
    ("accuracy_pct", "accuracy", 100.0),
    ("shared_pct", "shared_ratio", 100.0),
    ("audit_pct", "audit_rate", 100.0),
    ("js_distance", "prediction_js_distance_to_retrain", 1.0),
    ("router_seconds", "server_routing_seconds", 1.0),
    ("retained_acc_pct", "retain_accuracy", 100.0),
    ("macro_f1", "macro_f1", 1.0),
]


def get_key(cfg: dict, dotted: str):
    node = cfg
    for part in dotted.split("."):
        node = node[part]
    return node


def run_name(param: str, value, seed: int) -> str:
    return f"datasense_n5_{PARAMS[param][1]}{value}_seed{seed}"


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


def run_one(args: argparse.Namespace, param: str, value, seed: int) -> str:
    name = run_name(param, value, seed)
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
        "--set", f"{PARAMS[param][0]}={value}",
    ]
    if args.reuse_retrain:
        cmd.append(f"unlearning.retrain_checkpoint={retrain_checkpoint(args, seed)}")
    # Share the CPU cores between parallel runs instead of oversubscribing them.
    threads = str(max(1, (os.cpu_count() or 1) // args.jobs))
    env = {**os.environ, "OMP_NUM_THREADS": threads, "MKL_NUM_THREADS": threads}
    with (out / "console.log").open("w", encoding="utf-8") as log:
        code = subprocess.call(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
    return f"{'done ' if code == 0 else 'FAIL '} {name} (exit {code}, log: {out / 'console.log'})"


def collect(dirs: list[Path], base_cfg: dict) -> list[dict]:
    """Read finished DataSense 5-client runs that differ from the default in at
    most one of K, T_R, delta (all other router settings must match)."""
    defaults = {p: get_key(base_cfg, key) for p, (key, _) in PARAMS.items()}
    base_tau = base_cfg["router"]["tau"]
    rows = []
    for base in dirs:
        for res in sorted(base.glob("*/results.json")):
            cfg_path = res.parent / "config.yaml"
            if not cfg_path.exists():
                continue
            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            if cfg["dataset"]["name"] != "datasense" or cfg["federation"]["n_clients"] != 5:
                continue
            if abs(float(cfg["router"]["tau"]) - float(base_tau)) > 1e-9:
                continue
            values = {p: get_key(cfg, key) for p, (key, _) in PARAMS.items()}
            changed = [p for p in PARAMS if float(values[p]) != float(defaults[p])]
            if len(changed) > 1:
                continue
            pm = json.loads(res.read_text(encoding="utf-8"))["paper_metrics"]
            row = {
                "param": changed[0] if changed else "default",
                "value": values[changed[0]] if changed else "",
                "seed": cfg.get("training_seed", cfg["seed"]),
                "run": str(res.parent),
            }
            for col, key, scale in METRICS:
                row[col] = float(pm[key]) * scale
            rows.append(row)
    return rows


def summarise(group: list[dict]) -> dict:
    out = {"n_seeds": len(group), "seeds": " ".join(str(r["seed"]) for r in group)}
    for col, _, _ in METRICS:
        vals = [r[col] for r in group]
        out[f"{col}_mean"] = round(statistics.mean(vals), 4)
        out[f"{col}_std"] = round(statistics.stdev(vals), 4) if len(vals) > 1 else ""
    return out


def aggregate(args: argparse.Namespace, base_cfg: dict) -> None:
    dirs = [args.output_dir] + ([args.baseline_dir] if args.baseline_dir else [])
    rows = collect(dirs, base_cfg)
    if not rows:
        print("No finished runs found.")
        return

    # One row per (setting, seed); a seed found in both directories counts once.
    unique = {}
    for r in rows:
        unique.setdefault((r["param"], str(r["value"]), r["seed"]), r)
    rows = sorted(unique.values(), key=lambda r: (r["param"], float(r["value"] or 0), r["seed"]))

    per_seed = args.output_dir / "routing_sweep_per_seed.csv"
    with per_seed.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["param", "value", "seed"] + [m[0] for m in METRICS] + ["run"])
        w.writeheader()
        w.writerows(rows)

    # Table layout: each parameter block lists its values in order, with the
    # default row (marked is_default=1) placed at its own value.
    defaults = {p: get_key(base_cfg, key) for p, (key, _) in PARAMS.items()}
    default_group = [r for r in rows if r["param"] == "default"]
    summary = args.output_dir / "routing_sweep_summary.csv"
    fields = ["param", "value", "is_default", "n_seeds", "seeds"]
    for col, _, _ in METRICS:
        fields += [f"{col}_mean", f"{col}_std"]
    with summary.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for param in PARAMS:
            groups = {}
            for r in rows:
                if r["param"] == param:
                    groups.setdefault(float(r["value"]), []).append(r)
            if default_group:
                groups[float(defaults[param])] = default_group
            for value in sorted(groups):
                shown = int(value) if param == "K" or param == "T_R" else value
                w.writerow({
                    "param": param,
                    "value": shown,
                    "is_default": int(value == float(defaults[param])),
                    **summarise(groups[value]),
                })
    print(f"Wrote {summary}\nWrote {per_seed}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH,
                    help="DataSense extraction directory (attack/benign *_10sec.csv) or a CSV file")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--output-dir", type=Path, default=ROOT / "results" / "routing_sweep_datasense_n5")
    ap.add_argument("--K", type=int, nargs="*", default=DEFAULT_VALUES["K"], help="non-default K (blocks.n_groups)")
    ap.add_argument("--T-R", dest="T_R", type=int, nargs="*", default=DEFAULT_VALUES["T_R"], help="non-default T_R")
    ap.add_argument("--delta", type=float, nargs="*", default=DEFAULT_VALUES["delta"], help="non-default delta")
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--run-default", action="store_true",
                    help="also re-run the default setting (otherwise supply it with --baseline-dir)")
    ap.add_argument("--jobs", type=int, default=1, help="runs executed in parallel")
    ap.add_argument("--baseline-dir", type=Path,
                    help="extra directory of finished runs to include in the CSV (e.g. the default runs)")
    ap.add_argument("--reuse-retrain", action="store_true",
                    help="load each seed's retrained reference model from --baseline-dir instead of retraining")
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()
    args.config = args.config.resolve()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    base_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    if not args.aggregate_only:
        args.data_path = args.data_path.resolve()
        if args.reuse_retrain and args.baseline_dir is None:
            ap.error("--reuse-retrain needs --baseline-dir")
        if args.baseline_dir:
            args.baseline_dir = args.baseline_dir.resolve()
        settings = [(p, v) for p in PARAMS for v in getattr(args, p)]
        if args.run_default:
            settings.append(("K", get_key(base_cfg, PARAMS["K"][0])))
        jobs = [(p, v, s) for p, v in settings for s in args.seeds]
        print(f"{len(jobs)} runs, {args.jobs} at a time -> {args.output_dir}")
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for msg in pool.map(lambda job: run_one(args, *job), jobs):
                print(msg, flush=True)

    aggregate(args, base_cfg)


if __name__ == "__main__":
    main()
