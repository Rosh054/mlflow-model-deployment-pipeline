"""Feature preprocessing pipeline for churn classification."""

from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL_FEATURES = ["contract_type", "payment_method", "internet_service"]
NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "support_tickets",
    "late_payments",
    "usage_gb",
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def build_preprocessor() -> ColumnTransformer:
    """Build a sklearn preprocessing pipeline for churn features."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """Select feature columns from a raw dataframe."""
    return df[FEATURE_COLUMNS].copy()


def save_preprocessor(preprocessor: ColumnTransformer, path: str) -> None:
    """Persist the fitted preprocessor."""
    joblib.dump(preprocessor, path)


def load_preprocessor(path: str) -> ColumnTransformer:
    """Load a persisted preprocessor."""
    return joblib.load(path)


def features_to_dict(row: dict[str, Any]) -> dict[str, Any]:
    """Extract feature fields from a prediction request dict."""
    return {col: row[col] for col in FEATURE_COLUMNS if col in row}
