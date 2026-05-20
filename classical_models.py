"""
classical_models.py
────────────────────
Train and evaluate classical ML classifiers on TF-IDF features.
Supports: Logistic Regression, SVM, Random Forest, XGBoost.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Individual model builders
# ─────────────────────────────────────────────────────────────────────────────

def build_logistic_regression(C: float = 1.0, max_iter: int = 1000) -> LogisticRegression:
    return LogisticRegression(
        C=C,
        max_iter=max_iter,
        solver="lbfgs",
        multi_class="multinomial",
        random_state=42,
        n_jobs=-1,
    )


def build_svm(C: float = 1.0) -> CalibratedClassifierCV:
    svc = LinearSVC(C=C, random_state=42, max_iter=2000)
    return CalibratedClassifierCV(svc)  # wrap for predict_proba


def build_random_forest(n_estimators: int = 200) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=20,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1,
    )


def build_xgboost(n_estimators: int = 200, learning_rate: float = 0.1):
    if not XGB_AVAILABLE:
        raise ImportError("xgboost not installed — run: pip install xgboost")
    return xgb.XGBClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=6,
        random_state=42,
        n_jobs=-1,
        eval_metric="mlogloss",
    )


# ─────────────────────────────────────────────────────────────────────────────
# ModelTrainer
# ─────────────────────────────────────────────────────────────────────────────

MODEL_REGISTRY = {
    "logistic_regression": build_logistic_regression,
    "svm": build_svm,
    "random_forest": build_random_forest,
    "xgboost": build_xgboost,
}


class ModelTrainer:
    """
    Train, evaluate, and persist multiple ML classifiers.

    Usage
    -----
    trainer = ModelTrainer(label_names=["anxiety", "depression", ...])
    results = trainer.train_all(X_train, y_train, X_test, y_test)
    trainer.save_best("results/models/")
    """

    def __init__(self, label_names: Optional[List[str]] = None, cv_folds: int = 5):
        self.label_names = label_names
        self.cv_folds = cv_folds
        self._trained: Dict[str, object] = {}
        self._results: List[dict] = []

    # ── Public API ────────────────────────────────────────────────────────────

    def train_all(
        self,
        X_train,
        y_train,
        X_test,
        y_test,
        models: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Train every registered model and return a comparison DataFrame."""
        models = models or list(MODEL_REGISTRY.keys())
        for name in models:
            if name == "xgboost" and not XGB_AVAILABLE:
                logger.warning("Skipping XGBoost — not installed.")
                continue
            logger.info("Training %s …", name)
            self._train_one(name, X_train, y_train, X_test, y_test)
        return self.results_df()

    def train_one(
        self,
        name: str,
        X_train,
        y_train,
        X_test,
        y_test,
    ) -> dict:
        return self._train_one(name, X_train, y_train, X_test, y_test)

    def results_df(self) -> pd.DataFrame:
        return pd.DataFrame(self._results).sort_values("test_f1", ascending=False)

    def best_model(self):
        if not self._results:
            raise ValueError("No models trained yet.")
        best_name = max(self._results, key=lambda r: r["test_f1"])["model"]
        return self._trained[best_name]

    def save_best(self, output_dir: str) -> Path:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        best = self.best_model()
        name = max(self._results, key=lambda r: r["test_f1"])["model"]
        path = Path(output_dir) / f"best_{name}.pkl"
        joblib.dump(best, path)
        logger.info("Saved best model (%s) → %s", name, path)
        return path

    def save_all(self, output_dir: str) -> List[Path]:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        paths = []
        for name, model in self._trained.items():
            path = Path(output_dir) / f"{name}.pkl"
            joblib.dump(model, path)
            paths.append(path)
        return paths

    @staticmethod
    def load(path: str):
        return joblib.load(path)

    # ── Internals ─────────────────────────────────────────────────────────────

    def _train_one(self, name: str, X_train, y_train, X_test, y_test) -> dict:
        builder = MODEL_REGISTRY[name]
        model = builder()
        t0 = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - t0

        # Cross-val on training data
        cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=42)
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_weighted", n_jobs=-1)

        # Test set evaluation
        y_pred = model.predict(X_test)
        test_acc = accuracy_score(y_test, y_pred)
        test_f1 = f1_score(y_test, y_pred, average="weighted")

        result = {
            "model": name,
            "cv_f1_mean": round(cv_scores.mean(), 4),
            "cv_f1_std": round(cv_scores.std(), 4),
            "test_accuracy": round(test_acc, 4),
            "test_f1": round(test_f1, 4),
            "train_time_sec": round(train_time, 2),
        }

        logger.info(
            "[%s] CV F1=%.4f±%.4f | Test Acc=%.4f | Test F1=%.4f | %.1fs",
            name,
            result["cv_f1_mean"],
            result["cv_f1_std"],
            test_acc,
            test_f1,
            train_time,
        )

        # Detailed classification report
        report = classification_report(
            y_test,
            y_pred,
            target_names=self.label_names,
            output_dict=True,
        )
        result["classification_report"] = report
        result["confusion_matrix"] = confusion_matrix(y_test, y_pred).tolist()

        self._trained[name] = model
        self._results.append(result)
        return result
