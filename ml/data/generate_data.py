"""Generate a deterministic synthetic customer churn dataset."""

from pathlib import Path

import numpy as np
import pandas as pd

RANDOM_SEED = 42
DEFAULT_N_ROWS = 5000

FEATURE_COLUMNS = [
    "customer_id",
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "contract_type",
    "payment_method",
    "internet_service",
    "support_tickets",
    "late_payments",
    "usage_gb",
]

TARGET_COLUMN = "churn"

CONTRACT_TYPES = ["Month-to-month", "One year", "Two year"]
PAYMENT_METHODS = ["Electronic check", "Mailed check", "Bank transfer", "Credit card"]
INTERNET_SERVICES = ["DSL", "Fiber optic", "None"]


def generate_churn_dataset(n_rows: int = DEFAULT_N_ROWS, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate synthetic churn data with a deterministic random seed."""
    rng = np.random.default_rng(seed)

    tenure_months = rng.integers(1, 73, size=n_rows)
    monthly_charges = np.round(rng.uniform(20, 120, size=n_rows), 2)
    charge_factor = rng.uniform(0.8, 1.2, size=n_rows)
    total_charges = np.round(monthly_charges * tenure_months * charge_factor, 2)
    contract_type = rng.choice(CONTRACT_TYPES, size=n_rows, p=[0.5, 0.3, 0.2])
    payment_method = rng.choice(PAYMENT_METHODS, size=n_rows)
    internet_service = rng.choice(INTERNET_SERVICES, size=n_rows, p=[0.3, 0.5, 0.2])
    support_tickets = rng.integers(0, 10, size=n_rows)
    late_payments = rng.integers(0, 6, size=n_rows)
    usage_gb = np.round(rng.uniform(10, 500, size=n_rows), 1)

    churn_prob = (
        0.15
        + 0.25 * (contract_type == "Month-to-month")
        + 0.1 * (monthly_charges > 80)
        + 0.08 * (late_payments >= 3)
        + 0.05 * (support_tickets >= 5)
        - 0.1 * (tenure_months > 24)
    )
    churn_prob = np.clip(churn_prob, 0.05, 0.85)
    churn = (rng.random(n_rows) < churn_prob).astype(int)

    df = pd.DataFrame(
        {
            "customer_id": [f"CUST-{i:05d}" for i in range(1, n_rows + 1)],
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "contract_type": contract_type,
            "payment_method": payment_method,
            "internet_service": internet_service,
            "support_tickets": support_tickets,
            "late_payments": late_payments,
            "usage_gb": usage_gb,
            "churn": churn,
        }
    )
    return df


def save_dataset(path: str | Path, n_rows: int = DEFAULT_N_ROWS, seed: int = RANDOM_SEED) -> Path:
    """Generate and persist the dataset to CSV."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    df = generate_churn_dataset(n_rows=n_rows, seed=seed)
    df.to_csv(output, index=False)
    return output


if __name__ == "__main__":
    save_dataset("data/churn_dataset.csv")
