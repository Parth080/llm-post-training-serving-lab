"""Bounded, strict JSON parsing for model outputs.

Rules: the output must be exactly one JSON value, with only surrounding whitespace.
Rejected: duplicate keys, non-finite numbers (the NaN/Infinity literals and float
literals such as 1e999 that overflow to infinity), integers too long for Python to
convert, oversized input and deep nesting. Every failure gets a stable error code, so
parse failures can be counted apart from schema and correctness failures.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

MAX_CHARS = 16_000  # bounds parsing work on runaway generations
MAX_DEPTH = 32  # nesting limit for objects and arrays


@dataclass(frozen=True)
class ParseResult:
    """Outcome of `parse_strict`: the parsed value, or a stable error code."""

    ok: bool
    value: Any = None
    error: str | None = None  # stable code, e.g. "trailing_text"
    detail: str | None = None  # short human-readable context


class _DuplicateKeyError(ValueError):
    pass


class _NonFiniteError(ValueError):
    pass


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise _DuplicateKeyError(k)
        out[k] = v
    return out


def _reject_constant(name: str) -> Any:
    raise _NonFiniteError(name)


def _finite_float(literal: str) -> float:
    # json turns an out-of-range literal such as 1e999 into inf without complaint.
    value = float(literal)
    if not math.isfinite(value):
        raise _NonFiniteError(literal)
    return value


_DECODER = json.JSONDecoder(
    object_pairs_hook=_no_duplicates, parse_constant=_reject_constant, parse_float=_finite_float
)


def _depth(value: Any) -> int:
    """Nesting depth, computed iteratively so hostile input cannot exhaust the stack."""
    deepest, stack = 0, [(value, 1)]
    while stack:
        v, d = stack.pop()
        if isinstance(v, dict | list):
            deepest = max(deepest, d)
            children = v.values() if isinstance(v, dict) else v
            stack.extend((c, d + 1) for c in children)
    return deepest


def parse_strict(text: str | None, *, max_chars: int = MAX_CHARS, max_depth: int = MAX_DEPTH) -> ParseResult:
    """Parse `text` as exactly one JSON value under the module's rules. Failures are returned, not raised."""
    if text is None or not text.strip():
        return ParseResult(False, error="empty")
    if len(text) > max_chars:
        return ParseResult(False, error="too_long", detail=f"{len(text)} > {max_chars} chars")
    s = text.strip()
    if s.startswith("```"):
        return ParseResult(False, error="code_fence")
    if s.startswith("<think>"):
        return ParseResult(False, error="think_block")
    try:
        value, end = _DECODER.raw_decode(s)
    except _DuplicateKeyError as e:
        return ParseResult(False, error="duplicate_key", detail=str(e)[:80])
    except _NonFiniteError as e:
        return ParseResult(False, error="non_finite_number", detail=str(e)[:80])
    except RecursionError:
        return ParseResult(False, error="too_deep")
    except json.JSONDecodeError as e:
        code = "leading_text" if s[:1] not in '{["-0123456789tfn' else "invalid_json"
        return ParseResult(False, error=code, detail=f"{e.msg} at char {e.pos}")
    except ValueError as e:  # integer with more digits than Python's int conversion limit
        return ParseResult(False, error="number_too_large", detail=str(e)[:80])
    if end != len(s):
        return ParseResult(False, error="trailing_text", detail=repr(s[end : end + 40]))
    if _depth(value) > max_depth:
        return ParseResult(False, error="too_deep")
    return ParseResult(True, value=value)
