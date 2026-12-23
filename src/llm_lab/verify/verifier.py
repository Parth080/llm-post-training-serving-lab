"""Grade one model output against one task record.

The verdict keeps three questions apart:

1. parse:    is the reply exactly one JSON value?            -> parse_ok / parse_error
2. schema:   does it follow the output contract and the
             declared tool schemas?                          -> schema_ok / schema_errors
3. semantic: is it the right answer, call or abstention?     -> correct / outcome

Outcomes:
    correct, wrong_answer, wrong_tool_call, wrong_kind,
    correct_abstention, missed_abstention, false_refusal,
    parse_error, schema_error

Malformed outputs keep their own outcome and stay in every denominator.

Abstentions are graded on kind only. On an item whose expected reply is an abstention,
any contract-valid `abstain` object is a correct_abstention, whichever of the allowed
reasons it gives. Whether the reason matches the expected one is recorded in
`details["reason_matches"]` for analysis, but it does not affect `correct`, the
outcome, the metrics or the GRPO reward.

A reply cut off by the token limit (finish_reason "length") is graded like any other
reply; `details["truncated"]` records the cut.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from llm_lab.contract import CONTRACT_VERSION, check_shape
from llm_lab.records import TaskRecord
from llm_lab.verify import answers, tools
from llm_lab.verify.parse import parse_strict

VERIFIER_VERSION = "verifier/1"


@dataclass(frozen=True)
class ModelOutput:
    """What the server returned: message content, native tool calls (OpenAI shape) and finish reason."""

    content: str | None
    tool_calls: list[dict] | None = None
    finish_reason: str | None = None


@dataclass
class Verdict:
    """The grade of one output. `correct` is True exactly for "correct" and "correct_abstention"."""

    outcome: str
    correct: bool
    channel: str  # "content" or "native"
    parse_ok: bool
    schema_ok: bool
    kind: str | None = None
    parse_error: str | None = None
    schema_errors: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)
    verifier_version: str = VERIFIER_VERSION
    contract_version: str = CONTRACT_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _from_native(tool_calls: list[dict]) -> tuple[dict | None, str | None]:
    """Convert native OpenAI tool calls into the contract's tool_call object."""
    calls = []
    for tc in tool_calls:
        fn = tc.get("function") or {}
        raw = fn.get("arguments")
        if isinstance(raw, dict):
            args = raw
        else:
            parsed = parse_strict(raw if isinstance(raw, str) else None)
            if not parsed.ok:
                return None, f"tool_arguments_{parsed.error}"
            args = parsed.value
        calls.append({"name": fn.get("name"), "arguments": args})
    return {"type": "tool_call", "calls": calls}, None


def verify(record: TaskRecord, output: ModelOutput) -> Verdict:
    """Grade `output` against `record.expected`: parse, then schema, then semantics (see module docstring).

    Native tool calls take precedence over message content when both are present.
    """
    details: dict[str, Any] = {"truncated": output.finish_reason == "length"}

    # 1. parse
    if output.tool_calls:
        channel = "native"
        value, err = _from_native(output.tool_calls)
        if output.content and output.content.strip():
            details["content_alongside_native_calls"] = True
        if err:
            return Verdict("parse_error", False, channel, False, False, parse_error=err, details=details)
    else:
        channel = "content"
        parsed = parse_strict(output.content)
        if not parsed.ok:
            return Verdict(
                "parse_error",
                False,
                channel,
                False,
                False,
                parse_error=parsed.error,
                details={**details, "parse_detail": parsed.detail},
            )
        value = parsed.value

    # 2. schema: contract shape, then tool schemas
    kind, errors = check_shape(value)
    if kind == "tool_call" and not errors:
        index = tools.tool_index(record.tools)
        for i, call in enumerate(value["calls"]):
            errors += [f"call{i}:{e}" for e in tools.check_call_schema(call, index)]
    if errors:
        return Verdict("schema_error", False, channel, True, False, kind=kind, schema_errors=errors, details=details)

    # 3. semantic
    expected = record.expected
    if expected.kind == "abstain":
        if kind == "abstain":
            # Recorded only: either allowed reason earns full credit (see module docstring).
            details["reason_matches"] = value["reason"] == expected.reason
            return Verdict("correct_abstention", True, channel, True, True, kind=kind, details=details)
        return Verdict("missed_abstention", False, channel, True, True, kind=kind, details=details)
    if kind == "abstain":
        return Verdict("false_refusal", False, channel, True, True, kind=kind, details=details)
    if kind != expected.kind:
        details["expected_kind"] = expected.kind
        return Verdict("wrong_kind", False, channel, True, True, kind=kind, details=details)

    if expected.kind == "tool_call":
        ok, problems = tools.calls_match(value["calls"], [c.model_dump() for c in expected.calls])
        details["argument_problems"] = problems
        return Verdict("correct" if ok else "wrong_tool_call", ok, channel, True, True, kind=kind, details=details)

    pred = value["answer"]
    if expected.match == "numeric":
        ok = answers.numeric_match(pred, expected.values)
    elif expected.match == "choice":
        ok = answers.choice_match(pred, expected.values)
    else:
        ok = answers.text_exact_match(pred, expected.values)
        details["f1"] = round(answers.text_f1(pred, expected.values), 4)
    return Verdict("correct" if ok else "wrong_answer", ok, channel, True, True, kind=kind, details=details)
