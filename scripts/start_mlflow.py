#!/usr/bin/env python3
"""Start a local MLflow tracking server."""

import argparse
import os
import subprocess
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="Start MLflow tracking server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument(
        "--backend-store-uri",
        default=os.getenv("MLFLOW_BACKEND_STORE_URI", "sqlite:///mlflow.db"),
        help="SQLite backend (MLflow 3.x); artifacts still stored under ./mlruns",
    )
    parser.add_argument("--default-artifact-root", default="./mlruns")
    args = parser.parse_args()

    os.makedirs(args.default_artifact_root, exist_ok=True)

    cmd = [
        sys.executable,
        "-m",
        "mlflow",
        "server",
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--backend-store-uri",
        args.backend_store_uri,
        "--default-artifact-root",
        args.default_artifact_root,
    ]
    print(f"Starting MLflow server at http://{args.host}:{args.port}")
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
