"""
evaluator.py
────────────
Unified evaluation utilities — metrics, reports, and SHAP analysis.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────

def evaluate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    label_names: Optional[List[str]] = None,
) -> dict:
    """Return a dict of standard multi-class classification metrics."""
    metrics = {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "f1_weighted": round(f1_score(y_true, y_pred, average="weighted"), 4),
        "f1_macro": round(f1_score(y_true, y_pred, average="macro"), 4),
        "precision_weighted": round(precision_score(y_true, y_pred, average="weighted"), 4),
        "recall_weighted": round(recall_score(y_true, y_pred, average="weighted"), 4),
    }
    if y_proba is not None:
        try:
            metrics["roc_auc_ovr"] = round(
                roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted"), 4
            )
        except Exception:
            pass
    metrics["classification_report"] = classification_report(
        y_true, y_pred, target_names=label_names, output_dict=True
    )
    return metrics


def save_report(metrics: dict, path: str):
    """Persist the metrics dict as a JSON file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(metrics, fh, indent=2, default=str)
    logger.info("Report saved → %s", path)


def print_summary(metrics: dict):
    """Pretty-print key metrics to stdout."""
    print("\n" + "=" * 50)
    print("  EVALUATION SUMMARY")
    print("=" * 50)
    for key in ["accuracy", "f1_weighted", "f1_macro", "precision_weighted", "recall_weighted"]:
        if key in metrics:
            print(f"  {key:<25} {metrics[key]:.4f}")
    print("=" * 50 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# SHAP
# ─────────────────────────────────────────────────────────────────────────────

def plot_shap_summary(model, X_sample, feature_names: List[str], save_path: Optional[str] = None):
    """
    Generate SHAP summary bar plot for a tree or linear model.
    Falls back gracefully if SHAP is unavailable.
    """
    try:
        import shap
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("shap not installed — skipping SHAP plot.")
        return

    model_type = type(model).__name__.lower()
    if "forest" in model_type or "xgb" in model_type or "gradient" in model_type:
        explainer = shap.TreeExplainer(model)
    else:
        explainer = shap.LinearExplainer(model, X_sample, feature_perturbation="interventional")

    shap_values = explainer.shap_values(X_sample)

    plt.figure(figsize=(10, 6))
    if isinstance(shap_values, list):  # multi-class
        shap.summary_plot(shap_values[0], X_sample, feature_names=feature_names, plot_type="bar", show=False)
    else:
        shap.summary_plot(shap_values, X_sample, feature_names=feature_names, plot_type="bar", show=False)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
        logger.info("SHAP plot saved → %s", save_path)
    plt.show()
