#!/usr/bin/env python3
"""Seed demo prediction logs by calling the API."""

import argparse
import random
import sys

import httpx

SAMPLE_INSTANCES = [
    {
        "tenure_months": 12,
        "monthly_charges": 65.5,
        "total_charges": 786.0,
        "contract_type": "Month-to-month",
        "payment_method": "Electronic check",
        "internet_service": "Fiber optic",
        "support_tickets": 3,
        "late_payments": 2,
        "usage_gb": 120.5,
    },
    {
        "tenure_months": 48,
        "monthly_charges": 45.0,
        "total_charges": 2160.0,
        "contract_type": "Two year",
        "payment_method": "Bank transfer",
        "internet_service": "DSL",
        "support_tickets": 0,
        "late_payments": 0,
        "usage_gb": 80.0,
    },
    {
        "tenure_months": 6,
        "monthly_charges": 95.0,
        "total_charges": 570.0,
        "contract_type": "Month-to-month",
        "payment_method": "Electronic check",
        "internet_service": "Fiber optic",
        "support_tickets": 7,
        "late_payments": 4,
        "usage_gb": 250.0,
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed demo predictions via API")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--count", type=int, default=10)
    args = parser.parse_args()

    rng = random.Random(42)
    success = 0

    with httpx.Client(base_url=args.base_url, timeout=30.0) as client:
        ready = client.get("/ready")
        if ready.status_code != 200 or not ready.json().get("model_loaded"):
            print("API not ready or model not loaded. Run: make train && make api")
            sys.exit(1)

        for i in range(args.count):
            features = dict(rng.choice(SAMPLE_INSTANCES))
            features["monthly_charges"] = round(rng.uniform(30, 110), 2)
            features["tenure_months"] = rng.randint(1, 60)
            response = client.post("/predict", json={"features": features})
            if response.status_code == 200:
                success += 1
                body = response.json()
                label = body["predicted_label"]
                prob = body["predicted_probability"]
                print(f"[{i + 1}] {label} — {prob}")
            else:
                print(f"[{i + 1}] FAILED: {response.text}")

    print(f"\nSeeded {success}/{args.count} predictions")


if __name__ == "__main__":
    main()
