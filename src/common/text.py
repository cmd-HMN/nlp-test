from __future__ import annotations

import re

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.common.validation import is_missing_scalar

NEGATION_TOKENS: frozenset[str] = frozenset(
    {
        "no",
        "not",
        "nor",
        "never",
        "neither",
        "none",
        "nobody",
        "nothing",
        "nowhere",
        "hardly",
        "barely",
        "scarcely",
        "cannot",
        "without",
    }
)

STOP_WORDS: frozenset[str] = frozenset(ENGLISH_STOP_WORDS) - NEGATION_TOKENS

_HTML_TAG_RE: re.Pattern[str] = re.compile(r"<[^>]+>")
_URL_RE: re.Pattern[str] = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_NON_ALPHA_RE: re.Pattern[str] = re.compile(r"[^a-z\s]")
_WHITESPACE_RE: re.Pattern[str] = re.compile(r"\s+")

_CONTRACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bwon't\b"), "will not"),
    (re.compile(r"\bcan't\b"), "cannot"),
    (re.compile(r"\bshan't\b"), "shall not"),
    (re.compile(r"\bain't\b"), "is not"),
    (re.compile(r"\b([a-z]+)n't\b"), r"\1 not"),
    (re.compile(r"\b([a-z]+)'m\b"), r"\1 am"),
    (re.compile(r"\b([a-z]+)'re\b"), r"\1 are"),
    (re.compile(r"\b([a-z]+)'ve\b"), r"\1 have"),
    (re.compile(r"\b([a-z]+)'ll\b"), r"\1 will"),
    (re.compile(r"\b([a-z]+)'d\b"), r"\1 would"),
)


def _expand_contractions(text: str) -> str:
    expanded = text
    for pattern, replacement in _CONTRACTION_PATTERNS:
        expanded = pattern.sub(replacement, expanded)
    return expanded


def clean_review_text(value: object) -> str:
    if is_missing_scalar(value):
        return ""
    text = str(value).replace("\u2019", "'").replace("\u2018", "'").lower()
    text = _HTML_TAG_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = _expand_contractions(text)
    text = _NON_ALPHA_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    if not text:
        return ""
    tokens = [token for token in text.split(" ") if len(token) >= 2 and token not in STOP_WORDS]
    return " ".join(tokens)


def clean_text_series(series: pd.Series) -> pd.Series:
    cleaned = [clean_review_text(item) for item in series.tolist()]
    return pd.Series(cleaned, index=series.index, name=series.name, dtype="object")
