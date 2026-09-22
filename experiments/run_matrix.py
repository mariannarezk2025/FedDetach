"""Run a reproducible client-count/seed experiment matrix sequentially."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run FedDetach for each requested client count and seed"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--clients", type=int, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--skip-existing", action="store_true",
        help="skip a run when its results.json already exists",
    )
    parser.add_argument(
        "--no-retrain", action="store_true",
        help="disable the full-retraining reference (not a paper-complete run)",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if any(count < 2 for count in args.clients):
        raise ValueError("Every client count must be at least two")
    repository = Path(__file__).resolve().parents[1]
    config_path = args.config.expanduser().resolve()
    data_path = args.data_path.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    with config_path.open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    dataset_name = cfg["dataset"]["name"]

    for client_count in args.clients:
        for seed in args.seeds:
            run_name = f"{dataset_name}_n{client_count}_seed{seed}"
            result_path = output_dir / run_name / "results.json"
            if result_path.exists():
                if args.skip_existing:
                    print(f"Skipping completed run: {result_path.parent}")
                    continue
                raise FileExistsError(
                    f"Run already exists: {result_path.parent}. Choose another "
                    "output directory or pass --skip-existing."
                )
            command = [
                sys.executable,
                str(repository / "main.py"),
                "--config", str(config_path),
                "--data-path", str(data_path),
                "--output-dir", str(output_dir),
                "--run-name", run_name,
                "--clients", str(client_count),
                "--seed", str(seed),
            ]
            if args.no_retrain:
                command.extend([
                    "--set", "unlearning.run_retrain_baseline=false",
                ])
            print(" ".join(command))
            if not args.dry_run:
                subprocess.run(command, cwd=repository, check=True)


if __name__ == "__main__":
    main()
