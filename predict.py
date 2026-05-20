#!/usr/bin/env python
"""
predict.py
──────────
Run batch predictions on new Reddit posts.

Usage
-----
python predict.py --input data/new_posts.csv --model results/models/best_svm.pkl --output predictions.csv
python predict.py --text "I have been feeling really anxious lately and can't sleep"
"""

import argparse
import logging
import sys
from pathlib import Path

import joblib
import pandas as pd
import yaml

logging.basicConfig(format="%(asctime)s [%(levelname)s] — %(message)s", level=logging.INFO)
logger = logging.getLogger(__name__)


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


def predict_from_file(model_path: str, input_csv: str, output_csv: str, cfg: dict):
    from src.preprocessing.text_cleaner import TextCleaner
    from src.preprocessing.feature_engineer import TFIDFExtractor

    model = joblib.load(model_path)
    df = pd.read_csv(input_csv)
    text_col = cfg["data"]["text_column"]
    if text_col not in df.columns:
        # try common aliases
        for alias in ["selftext", "body", "text", "post"]:
            if alias in df.columns:
                df = df.rename(columns={alias: text_col})
                break

    cleaner = TextCleaner()
    df["cleaned_text"] = cleaner.clean_series(df[text_col].fillna(""))

    # TF-IDF — re-fit needed if no saved vectorizer; else load
    tfidf_path = Path(model_path).parent / "tfidf_vectorizer.pkl"
    if tfidf_path.exists():
        vec = joblib.load(tfidf_path)
        X = vec.transform(df["cleaned_text"])
    else:
        logger.warning("No saved TF-IDF vectorizer found; predictions may be unreliable.")
        from sklearn.feature_extraction.text import TfidfVectorizer
        vec = TfidfVectorizer(max_features=20_000)
        X = vec.fit_transform(df["cleaned_text"])

    preds = model.predict(X)
    try:
        proba = model.predict_proba(X)
        df["confidence"] = proba.max(axis=1).round(3)
    except AttributeError:
        pass
    df["predicted_category"] = preds

    df.to_csv(output_csv, index=False)
    logger.info("Predictions saved → %s", output_csv)


def predict_single(text: str, model_path: str, cfg: dict):
    from src.preprocessing.text_cleaner import TextCleaner
    import scipy.sparse as sp

    cleaner = TextCleaner()
    cleaned = cleaner.clean(text)

    model = joblib.load(model_path)
    tfidf_path = Path(model_path).parent / "tfidf_vectorizer.pkl"
    if tfidf_path.exists():
        vec = joblib.load(tfidf_path)
        X = vec.transform([cleaned])
    else:
        from sklearn.feature_extraction.text import TfidfVectorizer
        vec = TfidfVectorizer(max_features=100)
        X = vec.fit_transform([cleaned])

    pred = model.predict(X)[0]
    try:
        proba = model.predict_proba(X)[0]
        confidence = proba.max()
    except AttributeError:
        confidence = None

    print("\n" + "─" * 50)
    print(f"  Text:       {text[:80]}{'...' if len(text) > 80 else ''}")
    print(f"  Category:   {pred}")
    if confidence is not None:
        print(f"  Confidence: {confidence:.1%}")
    print("─" * 50 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Reddit Mental Health — Batch Predictor")
    parser.add_argument("--config",  default="config.yaml")
    parser.add_argument("--model",   required=True, help="Path to saved model .pkl")
    parser.add_argument("--input",   default=None,  help="CSV file of posts to classify")
    parser.add_argument("--output",  default="predictions.csv")
    parser.add_argument("--text",    default=None,  help="Single text string to classify")
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.text:
        predict_single(args.text, args.model, cfg)
    elif args.input:
        predict_from_file(args.model, args.input, args.output, cfg)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
