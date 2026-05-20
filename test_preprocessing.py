"""
test_preprocessing.py
─────────────────────
Unit tests for the text cleaning and feature extraction pipeline.
Run with: pytest tests/ -v
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
import numpy as np
import pandas as pd

from src.preprocessing.text_cleaner import TextCleaner
from src.preprocessing.feature_engineer import TFIDFExtractor, MetaFeatureExtractor, LabelHandler


# ─────────────────────────────────────────────────────────────────────────────
# TextCleaner tests
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def cleaner():
    return TextCleaner(remove_stopwords=True, lemmatize=True, min_word_count=3)


class TestTextCleaner:

    def test_removes_urls(self, cleaner):
        text = "Check this out http://reddit.com/r/anxiety today"
        cleaned = cleaner.clean(text)
        assert "http" not in cleaned
        assert "reddit.com" not in cleaned

    def test_removes_reddit_mentions(self, cleaner):
        text = "Posted in r/depression by u/throwaway123 yesterday"
        cleaned = cleaner.clean(text)
        assert "r/depression" not in cleaned
        assert "u/throwaway" not in cleaned

    def test_lowercases(self, cleaner):
        text = "I Feel Very ANXIOUS Today"
        cleaned = cleaner.clean(text)
        assert cleaned == cleaned.lower()

    def test_removes_punctuation(self, cleaner):
        text = "I'm feeling okay!!! Are you??? Wow..."
        cleaned = cleaner.clean(text)
        assert "!" not in cleaned
        assert "?" not in cleaned

    def test_expands_slang(self):
        cleaner = TextCleaner(remove_stopwords=False, lemmatize=False)
        text = "I have MH issues and PTSD"
        cleaned = cleaner.clean(text)
        assert "mental health" in cleaned.lower()
        assert "post traumatic" in cleaned.lower()

    def test_is_valid_short_text(self, cleaner):
        assert not cleaner.is_valid("ok")
        assert cleaner.is_valid("feeling really anxious lately and cannot cope")

    def test_handles_none(self, cleaner):
        assert cleaner.clean(None) == ""

    def test_handles_empty_string(self, cleaner):
        assert cleaner.clean("") == ""

    def test_clean_series(self, cleaner):
        texts = ["Hello world URL http://x.com", "I am feeling depressed"]
        results = cleaner.clean_series(texts)
        assert len(results) == 2
        assert all(isinstance(r, str) for r in results)

    def test_sentiment_negative(self, cleaner):
        scores = cleaner.get_sentiment("I hate my life, everything is terrible and hopeless")
        assert scores["compound"] < 0

    def test_sentiment_positive(self, cleaner):
        scores = cleaner.get_sentiment("I feel amazing and happy and grateful today!")
        assert scores["compound"] > 0


# ─────────────────────────────────────────────────────────────────────────────
# TFIDFExtractor tests
# ─────────────────────────────────────────────────────────────────────────────

class TestTFIDFExtractor:

    def test_fit_transform_shape(self):
        texts = ["anxiety depression mood", "panic attack severe", "happy day sunshine"]
        extractor = TFIDFExtractor(max_features=100)
        X = extractor.fit_transform(texts)
        assert X.shape[0] == 3
        assert X.shape[1] <= 100

    def test_transform_consistent(self):
        train = ["anxiety panic fear worry", "sad hopeless depressed empty"]
        test  = ["feeling anxious and scared"]
        extractor = TFIDFExtractor(max_features=50, min_df=1)
        extractor.fit_transform(train)
        X_test = extractor.transform(test)
        assert X_test.shape[0] == 1

    def test_feature_names(self):
        texts = ["anxiety panic", "depression sadness"]
        extractor = TFIDFExtractor(max_features=20, min_df=1)
        extractor.fit_transform(texts)
        assert len(extractor.feature_names) > 0


# ─────────────────────────────────────────────────────────────────────────────
# MetaFeatureExtractor tests
# ─────────────────────────────────────────────────────────────────────────────

class TestMetaFeatureExtractor:

    def test_extract_shape(self):
        texts = ["I feel very anxious today.", "Struggling with depression again."]
        extractor = MetaFeatureExtractor()
        df = extractor.extract(texts)
        assert df.shape[0] == 2
        assert "vader_compound" in df.columns
        assert "word_count" in df.columns

    def test_sentiment_columns_present(self):
        extractor = MetaFeatureExtractor()
        df = extractor.extract(["test text here"])
        for col in ["vader_compound", "vader_pos", "vader_neg", "vader_neu"]:
            assert col in df.columns

    def test_readability_columns_present(self):
        extractor = MetaFeatureExtractor()
        df = extractor.extract(["The quick brown fox jumps over the lazy dog."])
        assert "flesch_reading_ease" in df.columns

    def test_word_count_accurate(self):
        extractor = MetaFeatureExtractor()
        df = extractor.extract(["one two three four five"])
        assert df["word_count"].iloc[0] == 5


# ─────────────────────────────────────────────────────────────────────────────
# LabelHandler tests
# ─────────────────────────────────────────────────────────────────────────────

class TestLabelHandler:

    def test_encode_decode_roundtrip(self):
        labels = ["anxiety", "depression", "ptsd", "anxiety", "depression"]
        handler = LabelHandler()
        encoded = handler.fit_transform(labels)
        decoded = handler.inverse_transform(encoded)
        assert list(decoded) == labels

    def test_classes(self):
        labels = ["anxiety", "depression", "ptsd"]
        handler = LabelHandler()
        handler.fit_transform(labels)
        assert set(handler.classes) == {"anxiety", "depression", "ptsd"}


# ─────────────────────────────────────────────────────────────────────────────
# Integration test
# ─────────────────────────────────────────────────────────────────────────────

class TestPipeline:

    def test_end_to_end_tfidf(self):
        """Full pipeline: clean → tfidf → train LR → predict."""
        from sklearn.linear_model import LogisticRegression

        texts = [
            "I have severe anxiety and panic attacks every day",
            "Feeling depressed hopeless and empty inside",
            "Cannot sleep because of PTSD nightmares and flashbacks",
            "Social anxiety prevents me from leaving the house",
            "Depression has taken away my ability to enjoy life",
            "Anxiety is ruining my relationships and work",
        ]
        labels = ["anxiety", "depression", "ptsd", "anxiety", "depression", "anxiety"]

        cleaner = TextCleaner(remove_stopwords=True, lemmatize=False, min_word_count=2)
        cleaned = cleaner.clean_series(texts)

        extractor = TFIDFExtractor(max_features=200, min_df=1)
        X = extractor.fit_transform(cleaned)

        handler = LabelHandler()
        y = handler.fit_transform(labels)

        model = LogisticRegression(max_iter=500, random_state=42)
        model.fit(X, y)

        preds = model.predict(X)
        assert len(preds) == len(labels)
