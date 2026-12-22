"""Answer comparison: exact numeric match (GSM8K-style), SQuAD-style text match, choice letters."""

from __future__ import annotations

import re
import string
import unicodedata
from collections import Counter
from fractions import Fraction
from typing import Any

_NUMBER = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)$")


def parse_number(value: Any) -> Fraction | None:
    """Exact value of a number or numeric string such as "1,234", "$12.50" or "40%". None if not numeric."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, float):
        return Fraction(str(value)) if value == value and abs(value) != float("inf") else None
    if not isinstance(value, str):
        return None
    s = value.strip().replace(",", "").replace(" ", "")
    s = s.removeprefix("$").removesuffix("%")
    if not _NUMBER.match(s) or len(s) > 64:
        return None
    return Fraction(s)


def numeric_match(pred: Any, golds: list[Any]) -> bool:
    p = parse_number(pred)
    return p is not None and any(p == parse_number(g) for g in golds)


# SQuAD v2 official normalisation, plus NFC Unicode.
_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = set(string.punctuation)


def normalize_text(s: str) -> str:
    s = unicodedata.normalize("NFC", s).lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def text_exact_match(pred: Any, golds: list[Any]) -> bool:
    if not isinstance(pred, str | int | float) or isinstance(pred, bool):
        return False
    p = normalize_text(str(pred))
    return any(p == normalize_text(str(g)) for g in golds)


def text_f1(pred: Any, golds: list[Any]) -> float:
    """Best token-level F1 against the gold answers (the SQuAD metric)."""
    if not isinstance(pred, str | int | float) or isinstance(pred, bool):
        return 0.0
    p_tokens = normalize_text(str(pred)).split()
    best = 0.0
    for g in golds:
        g_tokens = normalize_text(str(g)).split()
        common = sum((Counter(p_tokens) & Counter(g_tokens)).values())
        if not p_tokens or not g_tokens:
            score = float(p_tokens == g_tokens)
        elif common == 0:
            score = 0.0
        else:
            precision, recall = common / len(p_tokens), common / len(g_tokens)
            score = 2 * precision * recall / (precision + recall)
        best = max(best, score)
    return best


_CHOICE = re.compile(r"^\(?([A-Za-z])[).:]?$")


def choice_match(pred: Any, golds: list[Any]) -> bool:
    """Multiple-choice letter: accepts "B", "(B)", "b." and the like."""
    if not isinstance(pred, str):
        return False
    m = _CHOICE.match(pred.strip())
    return bool(m) and any(m.group(1).upper() == str(g).strip().upper() for g in golds)
