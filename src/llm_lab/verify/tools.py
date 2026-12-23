"""Tool-call checks: conformance to the tool schemas, then argument correctness.

Schema conformance (is the call well-formed for the declared tools?):
allowed tool name, arguments object, required parameters present, no undeclared
parameters, value types and enums. This counts toward schema validity.

Argument correctness (is it the right call?): compared with the expected calls using
BFCL-style rules. Each expected parameter lists its acceptable values and may be
omittable. Strings are compared after normalisation, ints equal floats of the same
value, and parallel calls match in any order. Calls are compared as data and never
executed.
"""

from __future__ import annotations

import string
import unicodedata
from collections.abc import Iterable
from itertools import permutations
from typing import Any

# BFCL uses Python-flavoured type names; map them onto JSON Schema names.
_TYPE_ALIASES = {
    "dict": "object",
    "float": "number",
    "tuple": "array",
    "int": "integer",
    "bool": "boolean",
    "str": "string",
    "list": "array",
}
_MAX_SCHEMA_DEPTH = 8  # nesting limit when walking argument values against a schema


def tool_index(tools: Iterable[dict]) -> dict[str, dict]:
    """Map tool name -> parameters schema. Accepts OpenAI `{"type": "function", ...}` or bare form."""
    index = {}
    for t in tools:
        fn = t.get("function", t)
        index[fn["name"]] = fn.get("parameters") or {"type": "object", "properties": {}}
    return index


def _type_of(schema: dict) -> str | None:
    t = schema.get("type")
    return _TYPE_ALIASES.get(t, t) if isinstance(t, str) else None


def _type_ok(value: Any, json_type: str | None) -> bool:
    if json_type in (None, "any"):
        return True
    if json_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if json_type == "number":
        return isinstance(value, int | float) and not isinstance(value, bool)
    if json_type == "string":
        return isinstance(value, str)
    if json_type == "boolean":
        return isinstance(value, bool)
    if json_type == "array":
        return isinstance(value, list)
    if json_type == "object":
        return isinstance(value, dict)
    if json_type == "null":
        return value is None
    return False  # unknown type name in the tool schema: fail closed


def _check_value(value: Any, schema: dict, path: str, depth: int, errors: list[str]) -> None:
    if depth > _MAX_SCHEMA_DEPTH:
        errors.append(f"too_deep:{path}")
        return
    json_type = _type_of(schema)
    if not _type_ok(value, json_type):
        errors.append(f"wrong_type:{path}")
        return
    if "enum" in schema:
        # BFCL puts `enum` on array parameters to restrict each item, not the array itself.
        items = value if json_type == "array" else [value]
        if any(v not in schema["enum"] for v in items):
            errors.append(f"not_in_enum:{path}")
    if json_type == "array" and isinstance(schema.get("items"), dict):
        for i, item in enumerate(value):
            _check_value(item, schema["items"], f"{path}[{i}]", depth + 1, errors)
    if json_type == "object" and "properties" in schema:
        _check_object(value, schema, path, depth + 1, errors)


def _check_object(obj: dict, schema: dict, path: str, depth: int, errors: list[str]) -> None:
    props = schema.get("properties") or {}
    required = set(schema.get("required") or [])
    prefix = f"{path}." if path else ""
    for name in sorted(required):
        if name not in obj:
            errors.append(f"missing_argument:{prefix}{name}")
    for name, value in obj.items():
        if name not in props:
            if schema.get("additionalProperties") is not True:
                errors.append(f"unexpected_argument:{prefix}{name}")
            continue
        if value is None and name not in required:
            continue  # explicit null for an optional parameter means "use the default"
        _check_value(value, props[name], f"{prefix}{name}", depth, errors)


def check_call_schema(call: dict, tools: dict[str, dict]) -> list[str]:
    """Error codes for one normalised call `{"name", "arguments"}` against the declared tools."""
    name = call.get("name")
    if name not in tools:
        return ["unknown_tool"]
    args = call.get("arguments")
    if not isinstance(args, dict):
        return ["arguments_not_object"]
    errors: list[str] = []
    _check_object(args, tools[name], "", 0, errors)
    return errors


# ---------------------------------------------------------------- argument correctness

# BFCL's string normalisation deletes these characters before comparing.
_STRIP = str.maketrans("", "", string.whitespace + ",./-_*^")


def normalize_string(s: str) -> str:
    """BFCL-style: NFC Unicode, case-folded, whitespace and ,./-_*^ removed."""
    return unicodedata.normalize("NFC", s).casefold().translate(_STRIP)


def values_equal(actual: Any, expected: Any) -> bool:
    """BFCL-style equality: bools only equal bools, ints equal same-valued floats, strings are normalised."""
    if isinstance(actual, bool) or isinstance(expected, bool):
        return isinstance(actual, bool) and isinstance(expected, bool) and actual == expected
    if isinstance(actual, int | float) and isinstance(expected, int | float):
        return actual == expected
    if isinstance(actual, str) and isinstance(expected, str):
        return normalize_string(actual) == normalize_string(expected)
    if isinstance(actual, list) and isinstance(expected, list):
        return len(actual) == len(expected) and all(values_equal(a, e) for a, e in zip(actual, expected, strict=True))
    if isinstance(actual, dict) and isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(values_equal(actual[k], expected[k]) for k in actual)
    return actual is None and expected is None


NESTED = "$nested"  # marks an expected dict whose fields have their own acceptable values


def _arguments_match(args: dict, spec: dict[str, dict], path: str) -> list[str]:
    problems: list[str] = []
    for param, accept in spec.items():
        if param not in args:
            if not accept.get("may_omit", False):
                problems.append(f"missing_argument:{path}{param}")
        elif not any(value_matches(args[param], v, f"{path}{param}.") for v in accept["values"]):
            problems.append(f"wrong_value:{path}{param}")
    problems += [f"unexpected_argument:{path}{p}" for p in args if p not in spec]
    return problems


def value_matches(actual: Any, expected: Any, path: str = "") -> bool:
    """`expected` is a literal, or `{"$nested": {field: {"values": [...], "may_omit": bool}}}`."""
    if isinstance(expected, dict) and set(expected) == {NESTED}:
        return isinstance(actual, dict) and not _arguments_match(actual, expected[NESTED], path)
    if isinstance(expected, list) and isinstance(actual, list):
        return len(actual) == len(expected) and all(
            value_matches(a, e, f"{path}[{i}].") for i, (a, e) in enumerate(zip(actual, expected, strict=True))
        )
    return values_equal(actual, expected)


def call_matches(actual: dict, expected: dict) -> tuple[bool, list[str]]:
    """Compare one call with one expected call.

    `expected` is `{"name": str, "arguments": {param: {"values": [...], "may_omit": bool}}}`.
    """
    if actual.get("name") != expected["name"]:
        return False, ["wrong_tool"]
    problems = _arguments_match(actual.get("arguments") or {}, expected["arguments"], "")
    return not problems, problems


def calls_match(actual: list[dict], expected: list[dict]) -> tuple[bool, list[str]]:
    """Parallel calls match if some ordering pairs every call with an expected call."""
    if len(actual) != len(expected):
        return False, [f"call_count:{len(actual)}!={len(expected)}"]
    best: list[str] | None = None
    for order in permutations(range(len(actual))):  # at most 8! orderings (MAX_CALLS)
        problems: list[str] = []
        for i, j in enumerate(order):
            ok, p = call_matches(actual[j], expected[i])
            problems += [f"call{i}:{x}" for x in p]
        if not problems:
            return True, []
        if best is None or len(problems) < len(best):
            best = problems
    return False, best or []
