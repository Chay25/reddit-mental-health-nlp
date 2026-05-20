"""
text_cleaner.py
───────────────
Full NLP cleaning pipeline for Reddit mental-health posts.
"""

import re
import string
import unicodedata
from typing import List, Optional

import nltk
import spacy
from nltk.corpus import stopwords
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# ── Download NLTK resources (only once) ──────────────────────────────────────
for resource in ["stopwords", "punkt", "wordnet"]:
    try:
        nltk.data.find(f"tokenizers/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)

# ── Load spaCy model ─────────────────────────────────────────────────────────
try:
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
except OSError:
    import subprocess
    subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"], check=True)
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

STOP_WORDS = set(stopwords.words("english"))

# ── Mental-health specific slang / abbreviations ─────────────────────────────
SLANG_MAP = {
    r"\bMH\b": "mental health",
    r"\bBPD\b": "borderline personality disorder",
    r"\bPTSD\b": "post traumatic stress disorder",
    r"\bOCD\b": "obsessive compulsive disorder",
    r"\bADHD\b": "attention deficit hyperactivity disorder",
    r"\btbh\b": "to be honest",
    r"\bimo\b": "in my opinion",
    r"\bidk\b": "i do not know",
    r"\bngl\b": "not gonna lie",
    r"\bafaik\b": "as far as I know",
    r"\blmao\b": "laughing",
    r"\blol\b": "laughing",
    r"\bsmh\b": "shaking my head",
    r"\bwtf\b": "what the",
    r"\bomg\b": "oh my god",
    r"\bfml\b": "my life is bad",
    r"\baf\b": "very",
}

# ── Emoji mapping ─────────────────────────────────────────────────────────────
EMOJI_MAP = {
    "😢": " sad ",
    "😭": " crying ",
    "😔": " sad ",
    "😞": " disappointed ",
    "💀": " dead ",
    "❤️": " love ",
    "🙏": " please ",
    "😊": " happy ",
    "😡": " angry ",
    "😰": " anxious ",
    "😥": " worried ",
    "🥺": " pleading ",
}


class TextCleaner:
    """
    Configurable NLP cleaning pipeline.

    Parameters
    ----------
    remove_stopwords : bool
    lemmatize        : bool
    min_word_count   : int   – drop posts shorter than this after cleaning
    lowercase        : bool
    """

    def __init__(
        self,
        remove_stopwords: bool = True,
        lemmatize: bool = True,
        min_word_count: int = 5,
        lowercase: bool = True,
    ):
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize
        self.min_word_count = min_word_count
        self.lowercase = lowercase
        self._analyzer = SentimentIntensityAnalyzer()

    # ── Public API ────────────────────────────────────────────────────────────

    def clean(self, text: str) -> str:
        """Return a fully cleaned string."""
        text = self._to_str(text)
        text = self._replace_emojis(text)
        text = self._expand_slang(text)
        text = self._remove_urls(text)
        text = self._remove_emails(text)
        text = self._remove_reddit_markup(text)
        text = self._remove_html(text)
        if self.lowercase:
            text = text.lower()
        text = self._remove_punctuation(text)
        text = self._remove_extra_whitespace(text)
        if self.lemmatize:
            text = self._lemmatize(text)
        if self.remove_stopwords:
            text = self._strip_stopwords(text)
        text = self._remove_extra_whitespace(text)
        return text

    def clean_series(self, texts) -> List[str]:
        """Clean an iterable of texts (returns list)."""
        return [self.clean(t) for t in texts]

    def is_valid(self, text: str) -> bool:
        """Return True if cleaned text meets minimum word count."""
        return len(text.split()) >= self.min_word_count

    def get_sentiment(self, text: str) -> dict:
        """Return VADER compound, positive, negative, neutral scores."""
        return self._analyzer.polarity_scores(text)

    # ── Private helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _to_str(text) -> str:
        if text is None:
            return ""
        return str(text).strip()

    @staticmethod
    def _replace_emojis(text: str) -> str:
        for emoji, replacement in EMOJI_MAP.items():
            text = text.replace(emoji, replacement)
        # Strip remaining non-ASCII emoji-range characters
        text = unicodedata.normalize("NFKD", text)
        text = "".join(c for c in text if unicodedata.category(c) != "So")
        return text

    @staticmethod
    def _expand_slang(text: str) -> str:
        for pattern, replacement in SLANG_MAP.items():
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        return text

    @staticmethod
    def _remove_urls(text: str) -> str:
        return re.sub(r"http\S+|www\.\S+", " ", text)

    @staticmethod
    def _remove_emails(text: str) -> str:
        return re.sub(r"\S+@\S+\.\S+", " ", text)

    @staticmethod
    def _remove_reddit_markup(text: str) -> str:
        # Subreddit / user mentions
        text = re.sub(r"r/\w+|u/\w+", " ", text)
        # Bold, italics, headers
        text = re.sub(r"[*_#~^>]+", " ", text)
        return text

    @staticmethod
    def _remove_html(text: str) -> str:
        return re.sub(r"<[^>]+>", " ", text)

    @staticmethod
    def _remove_punctuation(text: str) -> str:
        translator = str.maketrans(string.punctuation, " " * len(string.punctuation))
        return text.translate(translator)

    @staticmethod
    def _remove_extra_whitespace(text: str) -> str:
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def _lemmatize(text: str) -> str:
        doc = nlp(text)
        return " ".join(token.lemma_ for token in doc if token.is_alpha)

    @staticmethod
    def _strip_stopwords(text: str) -> str:
        tokens = text.split()
        return " ".join(t for t in tokens if t not in STOP_WORDS)
