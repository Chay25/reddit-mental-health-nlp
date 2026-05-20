#!/usr/bin/env python
"""
train.py
────────
Main training script for the Reddit Mental Health NLP project.

Usage
-----
# Train all classical models
python train.py --model classical

# Fine-tune BERT
python train.py --model bert --epochs 3

# Train everything
python train.py --model all

# Custom paths
python train.py --model classical --data_dir data/raw --output results/
"""

import argparse
import logging
import os
import random
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

warnings.filterwarnings("ignore")
logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Seed
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ─────────────────────────────────────────────────────────────────────────────
# Data loading helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_data(data_dir: str, cfg: dict) -> pd.DataFrame:
    """
    Load all CSV files from data_dir and combine them into one DataFrame.
    Expected columns: post_text (or 'selftext'), category (or 'subreddit').
    """
    data_dir = Path(data_dir)
    csv_files = list(data_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in '{data_dir}'. "
            "Please download the dataset from Kaggle and place CSVs in data/raw/."
        )

    dfs = []
    for f in csv_files:
        try:
            df = pd.read_csv(f, low_memory=False)
            dfs.append(df)
            logger.info("Loaded %s — %d rows", f.name, len(df))
        except Exception as e:
            logger.warning("Failed to load %s: %s", f.name, e)

    df = pd.concat(dfs, ignore_index=True)
    logger.info("Total rows after combining: %d", len(df))

    # Normalize column names
    text_col   = cfg["data"]["text_column"]
    target_col = cfg["data"]["target_column"]
    col_aliases = {
        "selftext": text_col,
        "body": text_col,
        "subreddit": target_col,
        "label": target_col,
        "class": target_col,
    }
    df = df.rename(columns={k: v for k, v in col_aliases.items() if k in df.columns})

    if text_col not in df.columns:
        raise ValueError(f"Could not find text column. Available columns: {df.columns.tolist()}")
    if target_col not in df.columns:
        raise ValueError(f"Could not find label column. Available columns: {df.columns.tolist()}")

    df = df[[text_col, target_col] + (
        [cfg["data"]["date_column"]] if cfg["data"]["date_column"] in df.columns else []
    )].dropna(subset=[text_col, target_col])

    return df


def preprocess_data(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Run the full cleaning and feature-extraction pipeline."""
    from sklearn.model_selection import train_test_split
    from src.preprocessing.text_cleaner import TextCleaner
    from src.preprocessing.feature_engineer import MetaFeatureExtractor

    text_col   = cfg["data"]["text_column"]
    target_col = cfg["data"]["target_column"]
    pre_cfg    = cfg["preprocessing"]

    logger.info("Cleaning text …")
    cleaner = TextCleaner(
        remove_stopwords=pre_cfg["remove_stopwords"],
        lemmatize=pre_cfg["lemmatize"],
        min_word_count=pre_cfg["min_word_count"],
        lowercase=pre_cfg["lowercase"],
    )
    df["cleaned_text"] = cleaner.clean_series(df[text_col].fillna(""))
    df = df[df["cleaned_text"].apply(cleaner.is_valid)].reset_index(drop=True)

    logger.info("Extracting meta-features …")
    extractor = MetaFeatureExtractor()
    meta_df = extractor.extract(df[text_col].tolist())
    df = pd.concat([df.reset_index(drop=True), meta_df.reset_index(drop=True)], axis=1)

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Training routines
# ─────────────────────────────────────────────────────────────────────────────

def train_classical(df: pd.DataFrame, cfg: dict, output_dir: str):
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    from scipy.sparse import hstack
    import scipy.sparse as sp
    from src.preprocessing.feature_engineer import TFIDFExtractor, MetaFeatureExtractor
    from src.models.classical_models import ModelTrainer
    from src.utils.evaluator import evaluate, save_report, print_summary
    from src.utils.visualizer import plot_class_distribution, plot_model_comparison, plot_confusion_matrix

    text_col   = cfg["data"]["text_column"]
    target_col = cfg["data"]["target_column"]
    tfidf_cfg  = cfg["features"]["tfidf"]

    # ── Label encoding ──────────────────────────────────────────────────────
    le = LabelEncoder()
    y = le.fit_transform(df[target_col])
    label_names = le.classes_.tolist()
    logger.info("Classes (%d): %s", len(label_names), label_names)

    # ── Train / test split ──────────────────────────────────────────────────
    X_text = df["cleaned_text"].values
    X_meta = df[[c for c in df.columns if c not in
                 ["cleaned_text", text_col, target_col,
                  cfg["data"].get("date_column", "__none__")]]].select_dtypes("number").fillna(0).values

    X_train_txt, X_test_txt, X_train_meta, X_test_meta, y_train, y_test = train_test_split(
        X_text, X_meta, y,
        test_size=cfg["data"]["test_size"],
        stratify=y,
        random_state=cfg["project"]["seed"],
    )

    # ── TF-IDF ──────────────────────────────────────────────────────────────
    tfidf = TFIDFExtractor(**tfidf_cfg)
    X_train_tfidf = tfidf.fit_transform(X_train_txt)
    X_test_tfidf  = tfidf.transform(X_test_txt)

    # Combine TF-IDF + meta features
    X_train = hstack([X_train_tfidf, sp.csr_matrix(X_train_meta)])
    X_test  = hstack([X_test_tfidf,  sp.csr_matrix(X_test_meta)])

    # ── Train models ─────────────────────────────────────────────────────────
    trainer = ModelTrainer(label_names=label_names, cv_folds=cfg["training"]["cross_validation_folds"])
    results_df = trainer.train_all(X_train, y_train, X_test, y_test)

    print("\n📊 Model Comparison:")
    print(results_df[["model", "cv_f1_mean", "test_accuracy", "test_f1"]].to_string(index=False))

    # ── Save ─────────────────────────────────────────────────────────────────
    models_dir = Path(output_dir) / "models"
    trainer.save_all(str(models_dir))

    plots_dir = Path(output_dir) / "plots"
    plot_model_comparison(results_df, save_path=str(plots_dir / "model_comparison.png"))

    best_result = results_df.iloc[0]
    import numpy as _np
    cm = _np.array(best_result["confusion_matrix"])
    plot_confusion_matrix(cm, label_names, title=f"Confusion Matrix — {best_result['model']}",
                          save_path=str(plots_dir / "confusion_matrix.png"))

    save_report(results_df.to_dict("records"), str(Path(output_dir) / "reports" / "classical_results.json"))
    logger.info("✅ Classical ML training complete.")
    return results_df


def train_bert(df: pd.DataFrame, cfg: dict, output_dir: str):
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    from src.models.bert_model import BERTClassifier
    from src.utils.evaluator import evaluate, save_report, print_summary

    text_col   = cfg["data"]["text_column"]
    target_col = cfg["data"]["target_column"]
    bert_cfg   = cfg["bert"]

    le = LabelEncoder()
    y = le.fit_transform(df[target_col])
    label_names = le.classes_.tolist()

    X = df[text_col].fillna("").tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y.tolist(),
        test_size=cfg["data"]["test_size"],
        stratify=y,
        random_state=cfg["project"]["seed"],
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train,
        test_size=cfg["data"]["val_size"],
        random_state=cfg["project"]["seed"],
    )

    clf = BERTClassifier(
        num_labels=len(label_names),
        max_length=bert_cfg["max_length"],
        batch_size=bert_cfg["batch_size"],
        epochs=bert_cfg["epochs"],
        learning_rate=bert_cfg["learning_rate"],
        output_dir=str(Path(output_dir) / "bert_checkpoints"),
        label_names=label_names,
    )
    clf.fit(X_train, y_train, X_val, y_val)

    y_pred = clf.predict(X_test)
    metrics = evaluate(np.array(y_test), y_pred, label_names=label_names)
    print_summary(metrics)
    save_report(metrics, str(Path(output_dir) / "reports" / "bert_results.json"))

    clf.save(str(Path(output_dir) / "bert_model"))
    logger.info("✅ BERT fine-tuning complete.")
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Reddit Mental Health NLP — Training")
    parser.add_argument("--config",   default="config.yaml",  help="Path to config.yaml")
    parser.add_argument("--data_dir", default=None,            help="Override data directory")
    parser.add_argument("--output",   default=None,            help="Override output directory")
    parser.add_argument(
        "--model",
        choices=["classical", "bert", "all"],
        default="classical",
        help="Which model(s) to train",
    )
    parser.add_argument("--epochs",   type=int, default=None,  help="Override BERT epochs")
    args = parser.parse_args()

    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)

    if args.data_dir:
        cfg["data"]["raw_dir"] = args.data_dir
    if args.output:
        cfg["outputs"]["plots_dir"]   = str(Path(args.output) / "plots")
        cfg["outputs"]["reports_dir"] = str(Path(args.output) / "reports")
    if args.epochs:
        cfg["bert"]["epochs"] = args.epochs

    output_dir = str(Path(cfg["outputs"]["plots_dir"]).parent)
    set_seed(cfg["project"]["seed"])

    logger.info("Loading data from %s …", cfg["data"]["raw_dir"])
    df = load_data(cfg["data"]["raw_dir"], cfg)

    logger.info("Preprocessing …")
    df = preprocess_data(df, cfg)
    df.to_csv(Path(cfg["data"]["processed_dir"]) / "processed_data.csv", index=False)
    logger.info("Processed data saved.")

    if args.model in ("classical", "all"):
        train_classical(df, cfg, output_dir)
    if args.model in ("bert", "all"):
        train_bert(df, cfg, output_dir)

    logger.info("🎉 All training complete!")


if __name__ == "__main__":
    main()
