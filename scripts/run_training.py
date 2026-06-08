#!/usr/bin/env python3
"""Run the full training pipeline and register the best model."""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.training.train import register_best_model, train_all_models


def main() -> None:
    parser = argparse.ArgumentParser(description="Train churn models and register the best")
    parser.add_argument("--data-path", default="data/churn_dataset.csv")
    parser.add_argument("--registry-dir", default="models/registry")
    parser.add_argument("--version", default="1.0.0")
    parser.add_argument("--tracking-uri", default=os.getenv("MLFLOW_TRACKING_URI"))
    parser.add_argument("--experiment", default="customer-churn-classification")
    parser.add_argument("--n-rows", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    results = train_all_models(
        data_path=args.data_path,
        experiment_name=args.experiment,
        tracking_uri=args.tracking_uri,
        n_rows=args.n_rows,
        seed=args.seed,
    )

    registry_path = register_best_model(
        results["best"],
        registry_dir=args.registry_dir,
        version=args.version,
    )

    summary = {
        "best_model": results["best"]["model_name"],
        "run_id": results["best"]["run_id"],
        "metrics": results["best"]["metrics"],
        "registry_path": str(registry_path),
        "all_metrics": results["test_metrics"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
