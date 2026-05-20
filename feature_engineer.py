"""
feature_engineer.py
────────────────────
Feature extraction pipeline:
  • TF-IDF vectors
  • Sentence embeddings (all-MiniLM-L6-v2)
  • VADER sentiment scores
  • Readability / linguistic meta-features
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import textstat
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# TF-IDF
# ─────────────────────────────────────────────────────────────────────────────

class TFIDFExtractor:
    """Thin wrapper around sklearn TfidfVectorizer with sensible defaults."""

    def __init__(
        self,
        max_features: int = 20_000,
        ngram_range: Tuple[int, int] = (1, 2),
        sublinear_tf: bool = True,
        min_df: int = 2,
        max_df: float = 0.95,
    ):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            sublinear_tf=sublinear_tf,
            min_df=min_df,
            max_df=max_df,
        )

    def fit_transform(self, texts: List[str]):
        logger.info("Fitting TF-IDF on %d documents …", len(texts))
        return self.vectorizer.fit_transform(texts)

    def transform(self, texts: List[str]):
        return self.vectorizer.transform(texts)

    @property
    def feature_names(self) -> List[str]:
        return self.vectorizer.get_feature_names_out().tolist()


# ─────────────────────────────────────────────────────────────────────────────
# Sentence Embeddings
# ─────────────────────────────────────────────────────────────────────────────

class EmbeddingExtractor:
    """Generate dense sentence embeddings using SentenceTransformers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", batch_size: int = 64):
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            logger.info("Loading embedding model: %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)

    def encode(self, texts: List[str]) -> np.ndarray:
        self._load()
        logger.info("Encoding %d texts with %s …", len(texts), self.model_name)
        return self._model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Sentiment & Linguistic Features
# ─────────────────────────────────────────────────────────────────────────────

class MetaFeatureExtractor:
    """
    Extracts hand-crafted features:
      • VADER sentiment (compound, pos, neg, neu)
      • Readability scores
      • Lexical / linguistic statistics
    """

    def __init__(self):
        self._vader = SentimentIntensityAnalyzer()

    def extract(self, texts: List[str]) -> pd.DataFrame:
        logger.info("Extracting meta-features from %d texts …", len(texts))
        rows = [self._extract_one(t) for t in texts]
        return pd.DataFrame(rows)

    def _extract_one(self, text: str) -> dict:
        words = text.split()
        sentiment = self._vader.polarity_scores(text)

        return {
            # VADER
            "vader_compound": sentiment["compound"],
            "vader_pos": sentiment["pos"],
            "vader_neg": sentiment["neg"],
            "vader_neu": sentiment["neu"],
            # Readability
            "flesch_reading_ease": textstat.flesch_reading_ease(text),
            "flesch_kincaid_grade": textstat.flesch_kincaid_grade(text),
            "gunning_fog": textstat.gunning_fog(text),
            "dale_chall": textstat.dale_chall_readability_score(text),
            # Lexical
            "word_count": len(words),
            "char_count": len(text),
            "avg_word_len": np.mean([len(w) for w in words]) if words else 0,
            "unique_word_ratio": len(set(words)) / max(len(words), 1),
            "sentence_count": textstat.sentence_count(text),
            "avg_sentence_len": len(words) / max(textstat.sentence_count(text), 1),
            # Punctuation density
            "exclamation_count": text.count("!"),
            "question_count": text.count("?"),
            "caps_ratio": sum(c.isupper() for c in text) / max(len(text), 1),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Label Encoding
# ─────────────────────────────────────────────────────────────────────────────

class LabelHandler:
    """Encode / decode string labels to integers."""

    def __init__(self):
        self.encoder = LabelEncoder()

    def fit_transform(self, labels) -> np.ndarray:
        return self.encoder.fit_transform(labels)

    def transform(self, labels) -> np.ndarray:
        return self.encoder.transform(labels)

    def inverse_transform(self, encoded) -> np.ndarray:
        return self.encoder.inverse_transform(encoded)

    @property
    def classes(self) -> List[str]:
        return self.encoder.classes_.tolist()
