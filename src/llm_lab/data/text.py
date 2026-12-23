"""Text normalisation and n-grams for duplicate and contamination checks."""

from __future__ import annotations

import hashlib
import re
import unicodedata

_WORD = re.compile(r"[a-z0-9]+")


def words(text: str) -> list[str]:
    """Lower-cased alphanumeric tokens after NFKC normalisation; punctuation and spacing are ignored."""
    return _WORD.findall(unicodedata.normalize("NFKC", text).casefold())


def fingerprint(text: str) -> str:
    """Stable hash of the normalised text: equal for exact duplicates modulo case, spacing and punctuation."""
    return hashlib.sha256(" ".join(words(text)).encode()).hexdigest()[:16]


def ngram_hashes(text: str, n: int) -> set[bytes]:
    """Stable 8-byte hashes of every word n-gram (stable across processes, unlike hash())."""
    toks = words(text)
    return {
        hashlib.blake2b(" ".join(toks[i : i + n]).encode(), digest_size=8).digest() for i in range(len(toks) - n + 1)
    }


def short_hash(*parts: str) -> str:
    """First 12 hex digits of SHA-256 over the parts joined by a unit separator."""
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:12]
