"""Model configuration and hyperparameter definitions."""

from dataclasses import dataclass, field

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression


@dataclass
class ModelSpec:
    name: str
    estimator: object
    params: dict = field(default_factory=dict)


def get_model_specs() -> list[ModelSpec]:
    """Return the list of models to train and compare."""
    return [
        ModelSpec(
            name="logistic_regression",
            estimator=LogisticRegression(max_iter=1000, random_state=42),
            params={"max_iter": 1000, "solver": "lbfgs"},
        ),
        ModelSpec(
            name="random_forest",
            estimator=RandomForestClassifier(
                n_estimators=100, max_depth=10, random_state=42, n_jobs=-1
            ),
            params={"n_estimators": 100, "max_depth": 10},
        ),
        ModelSpec(
            name="hist_gradient_boosting",
            estimator=HistGradientBoostingClassifier(
                max_iter=100, learning_rate=0.1, random_state=42
            ),
            params={"max_iter": 100, "learning_rate": 0.1},
        ),
    ]


METRIC_NAMES = ["accuracy", "precision", "recall", "f1", "roc_auc"]
PRIMARY_METRIC = "f1"
