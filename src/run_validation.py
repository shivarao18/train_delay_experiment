"""Repeat model fitting on fixed prepared splits and summarize seed sensitivity."""

import os
from pathlib import Path
import subprocess
import sys

import pandas as pd


def main():
    root = Path(__file__).resolve().parents[1]
    results = []
    for seed in (42, 43, 44):
        env = dict(os.environ, RIDE_MODEL_SEED=str(seed))
        for script in ("module1_accuracy", "module2_uncertainty", "validate_intervals"):
            subprocess.run([sys.executable, f"src/{script}.py"], env=env, cwd=root, check=True)
        folder = root / "reports"
        if seed != 42:
            folder /= f"seed_{seed}"
        results.append(pd.read_csv(folder / "validation_day.csv"))
    data = pd.concat(results, ignore_index=True)
    keys = ["condition", "group", "pct", "method", "metric"]
    summary = data.groupby(keys)["estimate"].agg(["mean", "std", "min", "max"])
    summary.to_csv(root / "reports" / "seed_sensitivity.csv")


if __name__ == "__main__":
    main()
