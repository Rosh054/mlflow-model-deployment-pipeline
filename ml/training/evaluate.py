"""Model evaluation utilities."""

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray
) -> dict[str, float]:
    """Compute classification metrics for binary churn prediction."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
    }


def save_evaluation_artifacts(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_dir: str | Path,
    model_name: str,
) -> dict[str, str]:
    """Save confusion matrix plot and classification report as artifacts."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    report = classification_report(y_true, y_pred, output_dict=True)
    report_path = out / f"{model_name}_classification_report.json"
    report_path.write_text(json.dumps(report, indent=2))

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"],
        xlabel="Predicted",
        ylabel="Actual",
        title=f"Confusion Matrix — {model_name}",
    )
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"), ha="center", va="center", color="white")
    fig.tight_layout()
    cm_path = out / f"{model_name}_confusion_matrix.png"
    fig.savefig(cm_path)
    plt.close(fig)

    return {
        "classification_report": str(report_path),
        "confusion_matrix": str(cm_path),
    }


def select_best_run(runs: list[dict[str, Any]], metric: str = "f1") -> dict[str, Any]:
    """Select the best model run by the given metric."""
    if not runs:
        raise ValueError("No runs to compare")
    return max(runs, key=lambda r: r["metrics"].get(metric, 0.0))
