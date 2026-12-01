"""Small text helpers shared by the stitcher and the extraction validator."""

from __future__ import annotations

import re

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def normalize_text(text: str) -> str:
    """Lowercase, drop punctuation, collapse whitespace."""
    return " ".join(_NON_ALNUM.sub(" ", text.lower()).split())


def contains_phrase(phrase: str, normalized_haystack: str) -> bool:
    """Whole-word phrase match against already-normalized text."""
    needle = normalize_text(phrase)
    return bool(needle) and f" {needle} " in f" {normalized_haystack} "
