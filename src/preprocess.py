"""Text cleaning, source-leakage defense, and stylometric feature extraction for FAKTRIX."""

from __future__ import annotations

import re
import string
from typing import Dict, Iterable, List

import numpy as np

# Common publisher/wire tags in ISOT/WELFake that cause source leakage if left in text
LEAKAGE_PATTERNS = [
    r"\b(?:reuters|ap|associated press|upi|afp)\b",
    r"^[A-Z\s]{2,25}\s*\(Reuters\)\s*[-—–]?\s*",
    r"\(Reuters\)",
    r"https?://\S+|www\.\S+",
    r"<[^>]+>",
    r"@\w+",
]

# Lightweight lexicon for fast, dependency-free sensationalism & sentiment polarity cues
SENSATIONAL_WORDS = {
    "shocking", "unbelievable", "urgent", "exposed", "secret", "miracle", "leaked",
    "breaking", "banned", "censored", "furious", "insane", "alert", "hoax",
    "conspiracy", "mainstream", "whistleblower", "delete", "wake", "proof",
}
POSITIVE_WORDS = {
    "confirmed", "growth", "recovery", "improved", "record", "milestone", "safety",
    "progress", "steady", "effective", "verified", "benefit", "success", "clean",
}
NEGATIVE_WORDS = {
    "crisis", "warning", "ban", "furious", "panicking", "fraud", "scandal",
    "collapse", "danger", "threat", "delay", "risk", "fatal", "corrupt",
}


def strip_source_leakage(text: str) -> str:
    """Remove URLs, HTML tags, handles, and publisher wire tags to prevent shortcut learning."""
    cleaned = text or ""
    for pattern in LEAKAGE_PATTERNS:
        cleaned = re.sub(pattern, " ", cleaned, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", cleaned).strip()


def clean_text(text: str) -> str:
    """Normalize text for TF-IDF vectorization while defending against source leakage."""
    cleaned = strip_source_leakage(text)
    cleaned = cleaned.lower()
    cleaned = re.sub(r"[^a-z0-9\s']", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def fuse_title_and_body(title: str, body: str) -> str:
    """Concatenate article headline and body text cleanly."""
    t = (title or "").strip()
    b = (body or "").strip()
    if t and b:
        return f"{t}. {b}"
    return t or b


def extract_stylometric_features(raw_text: str) -> Dict[str, float]:
    """Compute interpretable linguistic & stylometric features from raw (un-lowercased) text."""
    text = raw_text or ""
    char_len = max(len(text), 1)
    words = re.findall(r"[A-Za-z0-9']+", text)
    word_count = max(len(words), 1)

    alpha_chars = [c for c in text if c.isalpha()]
    alpha_count = max(len(alpha_chars), 1)
    upper_count = sum(1 for c in alpha_chars if c.isupper())

    excl_count = text.count("!")
    quest_count = text.count("?")
    punct_count = sum(1 for c in text if c in string.punctuation)
    digit_count = sum(1 for c in text if c.isdigit())

    lower_words = [w.lower() for w in words]
    sensational_hits = sum(1 for w in lower_words if w in SENSATIONAL_WORDS)
    pos_hits = sum(1 for w in lower_words if w in POSITIVE_WORDS)
    neg_hits = sum(1 for w in lower_words if w in NEGATIVE_WORDS)
    sentiment_polarity = (pos_hits - neg_hits) / float(pos_hits + neg_hits + 1)

    return {
        "uppercase_ratio": round(upper_count / alpha_count, 4),
        "exclamation_density": round(excl_count / word_count, 4),
        "question_density": round(quest_count / word_count, 4),
        "punctuation_ratio": round(punct_count / char_len, 4),
        "digit_ratio": round(digit_count / char_len, 4),
        "sensational_ratio": round(sensational_hits / word_count, 4),
        "sentiment_polarity": round(sentiment_polarity, 4),
        "word_count_log": round(float(np.log1p(len(words))), 4),
    }


STYLOMETRIC_FEATURE_NAMES: List[str] = [
    "uppercase_ratio",
    "exclamation_density",
    "question_density",
    "punctuation_ratio",
    "digit_ratio",
    "sensational_ratio",
    "sentiment_polarity",
    "word_count_log",
]


def stylometric_matrix(texts: Iterable[str]) -> np.ndarray:
    """Convert an iterable of raw texts into a 2D NumPy array of stylometric features."""
    rows = []
    for t in texts:
        feats = extract_stylometric_features(t)
        rows.append([feats[k] for k in STYLOMETRIC_FEATURE_NAMES])
    return np.asarray(rows, dtype=np.float64)
