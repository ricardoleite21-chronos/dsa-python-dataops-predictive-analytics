"""Reproduz dados e experimentos, sem rede ou credenciais."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from .analysis import analyze
from .classify import run_classification
from .dataset import write_dataset
from .forecast import run_forecast
from .rl import run_rl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument(
        "--skip-deep",
        action="store_true",
        help="Executa modelos clássicos sem TensorFlow",
    )
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    df = write_dataset(out, args.days, args.seed)
    report = {
        "synthetic": True,
        "seed": args.seed,
        "days": args.days,
        "python": sys.version.split()[0],
        "dataset_sha256": hashlib.sha256(
            (out / "pipeline_runs.csv").read_bytes()
        ).hexdigest(),
        "analysis": analyze(df, out),
        "classification": run_classification(df, out, args.seed, not args.skip_deep),
        "forecast": run_forecast(df, out),
        "reinforcement_learning": run_rl(out, args.seed),
    }
    report["elapsed_seconds"] = round(time.perf_counter() - t, 3)
    (out / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    print("Selected:", report["classification"]["selected"])
    print("Runs:", len(df), "Elapsed:", report["elapsed_seconds"], "seconds")
    print("Metrics:", out / "metrics.json")


if __name__ == "__main__":
    main()
