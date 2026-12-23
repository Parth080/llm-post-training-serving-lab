"""Output contract for the structured track (version 1).

The model must reply with exactly one JSON object, with no prose around it, in one of
three shapes:

    {"type": "tool_call", "calls": [{"name": "<tool>", "arguments": {...}}, ...]}
    {"type": "answer",    "reasoning": <string, optional>, "answer": <string | number>,
                          "confidence": <0..1, optional>}
    {"type": "abstain",   "reason": "insufficient_evidence" | "no_suitable_tool",
                          "confidence": <0..1, optional>}

`reasoning` gives room for short worked steps (e.g. for maths) while keeping the reply
a single JSON value; it is bounded and never graded, only the `answer` is.

A refusal must be an `abstain` object with one of the two allowed reasons. Empty
strings, prose apologies and extra fields are not refusals: they fail the schema check.
The contract only constrains the reason to that set; the verifier does not grade which
reason was given (see `llm_lab.verify.verifier`). Tool calls may also arrive through the API's native `tool_calls`
field; the verifier normalises those into the same `tool_call` shape and records the
channel.

`check_shape` returns error codes rather than messages, so failures can be counted.
"""

from __future__ import annotations

from typing import Any

CONTRACT_VERSION = "output-contract/1"

KINDS = ("tool_call", "answer", "abstain")
ABSTAIN_REASONS = ("insufficient_evidence", "no_suitable_tool")
# Bounds keep replies short and grading cheap: parallel tool calls are matched by trying
# every ordering, so MAX_CALLS also caps that search at 8! permutations.
MAX_CALLS = 8
MAX_ANSWER_CHARS = 2000
MAX_REASONING_CHARS = 2000

_ALLOWED_KEYS = {
    "tool_call": {"type", "calls"},
    "answer": {"type", "reasoning", "answer", "confidence"},
    "abstain": {"type", "reason", "confidence"},
}
_REQUIRED_KEYS = {
    "tool_call": {"type", "calls"},
    "answer": {"type", "answer"},
    "abstain": {"type", "reason"},
}


def _is_number(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def check_shape(value: Any) -> tuple[str | None, list[str]]:
    """Validate a parsed value against the contract.

    Returns (kind, errors). `kind` is set when the `type` field names a known kind,
    even if other errors exist, so callers can still classify the attempt.
    """
    if not isinstance(value, dict):
        return None, ["not_object"]
    kind = value.get("type")
    if kind not in KINDS:
        return None, ["unknown_type" if "type" in value else "missing_type"]

    errors: list[str] = []
    errors += [f"missing_field:{k}" for k in sorted(_REQUIRED_KEYS[kind] - value.keys())]
    errors += [f"extra_field:{k}" for k in sorted(value.keys() - _ALLOWED_KEYS[kind])]

    if "confidence" in value:
        c = value["confidence"]
        if not _is_number(c) or not 0.0 <= c <= 1.0:
            errors.append("bad_confidence")

    if kind == "tool_call" and "calls" in value:
        errors += _check_calls(value["calls"])
    elif kind == "answer" and "answer" in value:
        a = value["answer"]
        if isinstance(a, str):
            if not a.strip():
                errors.append("empty_answer")
            elif len(a) > MAX_ANSWER_CHARS:
                errors.append("answer_too_long")
        elif not _is_number(a):
            errors.append("bad_answer_type")
        if "reasoning" in value:
            r = value["reasoning"]
            if not isinstance(r, str):
                errors.append("bad_reasoning_type")
            elif len(r) > MAX_REASONING_CHARS:
                errors.append("reasoning_too_long")
    elif kind == "abstain" and "reason" in value and value["reason"] not in ABSTAIN_REASONS:
        errors.append("bad_abstain_reason")
    return kind, errors


def _check_calls(calls: Any) -> list[str]:
    """Error codes for the `calls` list; per-call codes carry the call's index."""
    if not isinstance(calls, list):
        return ["calls_not_list"]
    if not calls:
        return ["no_calls"]
    if len(calls) > MAX_CALLS:
        return ["too_many_calls"]
    errors: list[str] = []
    for i, call in enumerate(calls):
        if not isinstance(call, dict):
            errors.append(f"call_not_object:{i}")
            continue
        if set(call) != {"name", "arguments"}:
            missing = {"name", "arguments"} - call.keys()
            extra = call.keys() - {"name", "arguments"}
            errors += [f"call_missing_field:{i}:{k}" for k in sorted(missing)]
            errors += [f"call_extra_field:{i}:{k}" for k in sorted(extra)]
        if "name" in call and (not isinstance(call["name"], str) or not call["name"]):
            errors.append(f"call_bad_name:{i}")
        if "arguments" in call and not isinstance(call["arguments"], dict):
            errors.append(f"arguments_not_object:{i}")
    return errors


def json_schema() -> dict[str, Any]:
    """The contract as a JSON Schema, for engines that constrain decoding (`response_format: json_schema`).

    It covers shape only: tool names and argument values are task-specific and checked by the verifier.
    Lengths and the confidence range are left to the verifier too, so a constrained reply is judged
    exactly like an unconstrained one.
    """
    confidence = {"type": "number"}
    return {
        "anyOf": [
            {
                "type": "object",
                "properties": {
                    "type": {"const": "tool_call"},
                    "calls": {
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "type": "object",
                            "properties": {"name": {"type": "string"}, "arguments": {"type": "object"}},
                            "required": ["name", "arguments"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["type", "calls"],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {
                    "type": {"const": "answer"},
                    "reasoning": {"type": "string"},
                    "answer": {"type": ["string", "number"]},
                    "confidence": confidence,
                },
                "required": ["type", "answer"],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {
                    "type": {"const": "abstain"},
                    "reason": {"enum": list(ABSTAIN_REASONS)},
                    "confidence": confidence,
                },
                "required": ["type", "reason"],
                "additionalProperties": False,
            },
        ]
    }
