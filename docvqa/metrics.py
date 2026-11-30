"""DocVQA metrics: ANLS (the official metric) and normalized exact match.

ANLS (Average Normalized Levenshtein Similarity, Biten et al. 2019) gives
partial credit for near-miss strings such as OCR-style typos, and zero credit
once the normalized edit distance passes a threshold (0.5 by default).
"""

from __future__ import annotations

import re
import string

_PUNCT = re.compile(f"[{re.escape(string.punctuation)}]")
_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    text = text.lower().strip()
    text = _PUNCT.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def nls(pred: str, gold: str) -> float:
    """Normalized Levenshtein similarity between two strings, in [0, 1]."""
    p, g = pred.lower().strip(), gold.lower().strip()
    if not p and not g:
        return 1.0
    return 1.0 - levenshtein(p, g) / max(len(p), len(g))


def anls_single(pred: str, golds: list[str], threshold: float = 0.5) -> float:
    best = max((nls(pred, g) for g in golds), default=0.0)
    return best if best >= threshold else 0.0


def anls(preds: list[str], golds: list[list[str]], threshold: float = 0.5) -> float:
    if len(preds) != len(golds):
        raise ValueError("preds and golds must have the same length")
    if not preds:
        return 0.0
    return sum(anls_single(p, g, threshold) for p, g in zip(preds, golds)) / len(preds)


def exact_match(preds: list[str], golds: list[list[str]]) -> float:
    if not preds:
        return 0.0
    hits = sum(any(normalize(p) == normalize(g) for g in gs) for p, gs in zip(preds, golds))
    return hits / len(preds)
