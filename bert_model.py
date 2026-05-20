"""
bert_model.py
─────────────
Fine-tune a BERT-based model (mental-bert or bert-base-uncased) for
multi-class mental health category classification.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset wrapper
# ─────────────────────────────────────────────────────────────────────────────

class MentalHealthDataset(Dataset):
    """
    Tokenized HuggingFace-compatible dataset.

    Parameters
    ----------
    texts  : list of raw (un-cleaned) post texts
    labels : list of integer class indices
    tokenizer : HuggingFace tokenizer
    max_length : token limit (default 256)
    """

    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        tokenizer,
        max_length: int = 256,
    ):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


# ─────────────────────────────────────────────────────────────────────────────
# BERT Classifier
# ─────────────────────────────────────────────────────────────────────────────

class BERTClassifier:
    """
    Wrapper for fine-tuning BERT on the mental health classification task.

    Usage
    -----
    clf = BERTClassifier(num_labels=15)
    clf.fit(train_texts, train_labels, val_texts, val_labels)
    preds = clf.predict(test_texts)
    clf.save("results/bert_model/")
    """

    DEFAULT_MODEL = "bert-base-uncased"
    MENTAL_BERT   = "mental/mental-bert-base-uncased"

    def __init__(
        self,
        num_labels: int,
        model_name: Optional[str] = None,
        max_length: int = 256,
        batch_size: int = 16,
        epochs: int = 3,
        learning_rate: float = 2e-5,
        warmup_ratio: float = 0.1,
        weight_decay: float = 0.01,
        output_dir: str = "results/bert_model",
        label_names: Optional[List[str]] = None,
    ):
        self.num_labels = num_labels
        self.max_length = max_length
        self.batch_size = batch_size
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.warmup_ratio = warmup_ratio
        self.weight_decay = weight_decay
        self.output_dir = output_dir
        self.label_names = label_names

        # Try domain-specific model first, fall back to base BERT
        self.model_name = model_name or self._resolve_model()
        logger.info("Using model: %s", self.model_name)

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model: Optional[AutoModelForSequenceClassification] = None
        self.trainer: Optional[Trainer] = None

    # ── Public API ────────────────────────────────────────────────────────────

    def fit(
        self,
        train_texts: List[str],
        train_labels: List[int],
        val_texts: Optional[List[str]] = None,
        val_labels: Optional[List[int]] = None,
    ) -> dict:
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, num_labels=self.num_labels
        )

        train_ds = MentalHealthDataset(train_texts, train_labels, self.tokenizer, self.max_length)
        eval_ds = (
            MentalHealthDataset(val_texts, val_labels, self.tokenizer, self.max_length)
            if val_texts is not None
            else None
        )

        training_args = TrainingArguments(
            output_dir=self.output_dir,
            num_train_epochs=self.epochs,
            per_device_train_batch_size=self.batch_size,
            per_device_eval_batch_size=self.batch_size * 2,
            learning_rate=self.learning_rate,
            warmup_ratio=self.warmup_ratio,
            weight_decay=self.weight_decay,
            evaluation_strategy="epoch" if eval_ds else "no",
            save_strategy="epoch",
            load_best_model_at_end=eval_ds is not None,
            metric_for_best_model="f1",
            logging_steps=50,
            report_to="none",  # disable wandb / tensorboard by default
            fp16=torch.cuda.is_available(),
        )

        callbacks = [EarlyStoppingCallback(early_stopping_patience=2)] if eval_ds else []

        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            compute_metrics=self._compute_metrics,
            callbacks=callbacks,
        )

        logger.info("Starting BERT fine-tuning …")
        self.trainer.train()
        return self.trainer.evaluate() if eval_ds else {}

    def predict(self, texts: List[str]) -> np.ndarray:
        assert self.model is not None, "Call .fit() before .predict()"
        ds = MentalHealthDataset(texts, [0] * len(texts), self.tokenizer, self.max_length)
        preds_output = self.trainer.predict(ds)
        return np.argmax(preds_output.predictions, axis=1)

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        assert self.model is not None
        ds = MentalHealthDataset(texts, [0] * len(texts), self.tokenizer, self.max_length)
        preds_output = self.trainer.predict(ds)
        logits = preds_output.predictions
        exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        return exp_logits / exp_logits.sum(axis=1, keepdims=True)

    def save(self, path: str):
        Path(path).mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        logger.info("BERT model saved → %s", path)

    @classmethod
    def load(cls, path: str, num_labels: int, **kwargs) -> "BERTClassifier":
        obj = cls.__new__(cls)
        obj.num_labels = num_labels
        obj.model_name = path
        obj.max_length = kwargs.get("max_length", 256)
        obj.batch_size = kwargs.get("batch_size", 32)
        obj.tokenizer = AutoTokenizer.from_pretrained(path)
        obj.model = AutoModelForSequenceClassification.from_pretrained(path)
        return obj

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _resolve_model(self) -> str:
        """Try mental-BERT first; fall back to bert-base-uncased."""
        try:
            AutoTokenizer.from_pretrained(self.MENTAL_BERT)
            return self.MENTAL_BERT
        except Exception:
            logger.warning("mental-bert unavailable; using %s", self.DEFAULT_MODEL)
            return self.DEFAULT_MODEL

    @staticmethod
    def _compute_metrics(eval_pred) -> dict:
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=1)
        return {
            "accuracy": accuracy_score(labels, preds),
            "f1": f1_score(labels, preds, average="weighted"),
        }
