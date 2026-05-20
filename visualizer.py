"""
visualizer.py
─────────────
All plotting utilities for the project.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
from wordcloud import WordCloud

logger = logging.getLogger(__name__)

# Style defaults
plt.rcParams.update(
    {
        "figure.dpi": 120,
        "figure.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.family": "DejaVu Sans",
    }
)

PALETTE = sns.color_palette("husl", 15)


def _save(fig, path: Optional[str]):
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight")
        logger.info("Saved plot → %s", path)
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# EDA Plots
# ─────────────────────────────────────────────────────────────────────────────

def plot_class_distribution(
    labels: pd.Series,
    title: str = "Post Distribution by Category",
    save_path: Optional[str] = None,
):
    counts = labels.value_counts()
    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(counts.index, counts.values, color=PALETTE[: len(counts)])
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Subreddit Category")
    ax.set_ylabel("Number of Posts")
    ax.tick_params(axis="x", rotation=45)
    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2,
            str(int(bar.get_height())),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    plt.tight_layout()
    _save(fig, save_path)


def plot_word_count_distribution(
    df: pd.DataFrame,
    text_col: str = "post_text",
    label_col: str = "category",
    save_path: Optional[str] = None,
):
    df = df.copy()
    df["word_count"] = df[text_col].str.split().str.len()
    fig, ax = plt.subplots(figsize=(10, 5))
    for cat in df[label_col].unique():
        subset = df[df[label_col] == cat]["word_count"]
        ax.hist(subset, bins=40, alpha=0.4, label=cat, density=True)
    ax.set_title("Word Count Distribution by Category")
    ax.set_xlabel("Word Count")
    ax.set_ylabel("Density")
    ax.legend(fontsize=8, ncol=3)
    plt.tight_layout()
    _save(fig, save_path)


def plot_sentiment_by_category(
    df: pd.DataFrame,
    sentiment_col: str = "vader_compound",
    label_col: str = "category",
    save_path: Optional[str] = None,
):
    fig, ax = plt.subplots(figsize=(12, 5))
    order = df.groupby(label_col)[sentiment_col].median().sort_values().index
    sns.boxplot(data=df, x=label_col, y=sentiment_col, order=order, palette="coolwarm", ax=ax)
    ax.axhline(0, color="red", linestyle="--", alpha=0.5, label="Neutral")
    ax.set_title("VADER Sentiment Compound Score by Category")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=45)
    ax.set_ylabel("Compound Sentiment (−1 = very negative, +1 = very positive)")
    plt.tight_layout()
    _save(fig, save_path)


def plot_covid_timeline(
    df: pd.DataFrame,
    date_col: str = "created_utc",
    sentiment_col: str = "vader_compound",
    save_path: Optional[str] = None,
):
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df["month"] = df[date_col].dt.to_period("M").astype(str)
    monthly = df.groupby("month")[sentiment_col].mean().reset_index()

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(monthly["month"], monthly[sentiment_col], color="#2E86AB", linewidth=2)
    ax.fill_between(monthly["month"], monthly[sentiment_col], alpha=0.15, color="#2E86AB")
    ax.axvline("2020-03", color="red", linestyle="--", label="COVID-19 Declared (Mar 2020)")
    ax.axvline("2021-07", color="green", linestyle="--", label="Vaccine rollout milestone")
    ax.set_title("Monthly Average Sentiment Across COVID-19 Timeline")
    ax.set_xlabel("Month")
    ax.set_ylabel("Avg VADER Compound Score")
    ax.legend()
    ax.tick_params(axis="x", rotation=90)
    plt.tight_layout()
    _save(fig, save_path)


# ─────────────────────────────────────────────────────────────────────────────
# Word Cloud
# ─────────────────────────────────────────────────────────────────────────────

def plot_wordclouds(
    df: pd.DataFrame,
    text_col: str = "cleaned_text",
    label_col: str = "category",
    max_categories: int = 6,
    save_path: Optional[str] = None,
):
    categories = df[label_col].value_counts().head(max_categories).index.tolist()
    n = len(categories)
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(16, 8))
    axes = axes.flatten()
    for i, cat in enumerate(categories):
        text = " ".join(df[df[label_col] == cat][text_col].dropna().values)
        wc = WordCloud(
            width=400,
            height=250,
            background_color="white",
            colormap="plasma",
            max_words=100,
            collocations=False,
        ).generate(text)
        axes[i].imshow(wc, interpolation="bilinear")
        axes[i].axis("off")
        axes[i].set_title(cat.replace("_", " ").title(), fontsize=12, fontweight="bold")
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")
    fig.suptitle("Top Words per Category", fontsize=14, fontweight="bold")
    plt.tight_layout()
    _save(fig, save_path)


# ─────────────────────────────────────────────────────────────────────────────
# Model Evaluation Plots
# ─────────────────────────────────────────────────────────────────────────────

def plot_confusion_matrix(
    cm: np.ndarray,
    labels: List[str],
    title: str = "Confusion Matrix",
    save_path: Optional[str] = None,
):
    fig, ax = plt.subplots(figsize=(max(8, len(labels)), max(7, len(labels) - 1)))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)
    plt.tight_layout()
    _save(fig, save_path)


def plot_model_comparison(
    results_df: pd.DataFrame,
    save_path: Optional[str] = None,
):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    metrics = ["test_accuracy", "test_f1"]
    titles = ["Test Accuracy", "Test F1 (Weighted)"]
    for ax, metric, title in zip(axes, metrics, titles):
        bars = ax.barh(results_df["model"], results_df[metric], color=PALETTE[: len(results_df)])
        ax.set_title(title, fontweight="bold")
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
        for bar in bars:
            ax.text(
                bar.get_width() + 0.005,
                bar.get_y() + bar.get_height() / 2,
                f"{bar.get_width():.2%}",
                va="center",
                fontsize=9,
            )
    fig.suptitle("Model Performance Comparison", fontsize=14, fontweight="bold")
    plt.tight_layout()
    _save(fig, save_path)


def plot_tsne_embeddings(
    embeddings: np.ndarray,
    labels: np.ndarray,
    label_names: List[str],
    save_path: Optional[str] = None,
):
    from sklearn.manifold import TSNE

    logger.info("Running t-SNE (this may take a moment) …")
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, n_iter=1000)
    reduced = tsne.fit_transform(embeddings)

    fig, ax = plt.subplots(figsize=(12, 9))
    for i, name in enumerate(label_names):
        mask = labels == i
        ax.scatter(reduced[mask, 0], reduced[mask, 1], label=name, alpha=0.6, s=15)
    ax.set_title("t-SNE of Sentence Embeddings")
    ax.legend(fontsize=7, ncol=2, markerscale=2)
    ax.set_xticks([])
    ax.set_yticks([])
    plt.tight_layout()
    _save(fig, save_path)
