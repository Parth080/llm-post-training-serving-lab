from fractions import Fraction

import pytest

from llm_lab.verify import answers, tools

SCHEMA = tools.tool_index(
    [
        {
            "name": "search",
            "parameters": {
                "type": "dict",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                    "score": {"type": "float"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "filters": {"type": "dict", "properties": {"lang": {"type": "string", "enum": ["en", "de"]}}},
                    "anything": {"type": "any"},
                },
                "required": ["query"],
            },
        }
    ]
)


@pytest.mark.parametrize(
    ("args", "errors"),
    [
        ({"query": "x"}, []),
        ({"query": "x", "limit": 3, "score": 2, "tags": ["a"], "filters": {"lang": "en"}, "anything": [1]}, []),
        ({"limit": 3}, ["missing_argument:query"]),
        ({"query": 1}, ["wrong_type:query"]),
        ({"query": "x", "limit": 2.0}, ["wrong_type:limit"]),
        ({"query": "x", "limit": False}, ["wrong_type:limit"]),
        ({"query": "x", "tags": ["a", 2]}, ["wrong_type:tags[1]"]),
        ({"query": "x", "filters": {"lang": "fr"}}, ["not_in_enum:filters.lang"]),
        ({"query": "x", "filters": {"region": "eu"}}, ["unexpected_argument:filters.region"]),
        ({"query": "x", "page": 2}, ["unexpected_argument:page"]),
    ],
)
def test_call_schema(args, errors):
    assert tools.check_call_schema({"name": "search", "arguments": args}, SCHEMA) == errors


def test_unknown_tool_and_non_object_arguments():
    assert tools.check_call_schema({"name": "rm", "arguments": {}}, SCHEMA) == ["unknown_tool"]
    assert tools.check_call_schema({"name": "search", "arguments": "q=x"}, SCHEMA) == ["arguments_not_object"]


@pytest.mark.parametrize(
    ("a", "b", "equal"),
    [
        ("New York", "new york", True),
        ("New-York.", "newyork", True),
        ("Zu\u0308rich", "Zürich", True),  # decomposed vs composed Unicode
        ("Zurich", "Zürich", False),
        (2, 2.0, True),
        (True, 1, False),
        ([1, 2], [1, 2], True),
        ([1, 2], [2, 1], False),
        ({"a": "X"}, {"a": "x"}, True),
        ({"a": 1}, {"a": 1, "b": 2}, False),
        (None, None, True),
        ("1", 1, False),
    ],
)
def test_values_equal(a, b, equal):
    assert tools.values_equal(a, b) is equal


def test_omittable_parameter_and_unexpected_argument():
    expected = {"name": "f", "arguments": {"x": {"values": [1]}, "y": {"values": [2], "may_omit": True}}}
    assert tools.call_matches({"name": "f", "arguments": {"x": 1}}, expected) == (True, [])
    assert tools.call_matches({"name": "f", "arguments": {"x": 1, "y": 3}}, expected)[1] == ["wrong_value:y"]
    assert tools.call_matches({"name": "f", "arguments": {"y": 2}}, expected)[1] == ["missing_argument:x"]
    assert tools.call_matches({"name": "f", "arguments": {"x": 1, "z": 0}}, expected)[1] == ["unexpected_argument:z"]


@pytest.mark.parametrize(
    ("pred", "value"),
    [
        (1234, Fraction(1234)),
        ("1,234", Fraction(1234)),
        ("$12.50", Fraction(25, 2)),
        ("40%", Fraction(40)),
        (" -3 ", Fraction(-3)),
        (".5", Fraction(1, 2)),
        (0.1, Fraction(1, 10)),
        ("12 apples", None),
        ("1e3", None),
        (True, None),
        (float("nan"), None),
        ("", None),
    ],
)
def test_parse_number(pred, value):
    assert answers.parse_number(pred) == value


def test_text_match_and_f1():
    assert answers.text_exact_match("The  Eiffel Tower!", ["Eiffel Tower"])
    assert not answers.text_exact_match("Eiffel", ["Eiffel Tower"])
    assert answers.text_f1("Eiffel", ["Eiffel Tower"]) == pytest.approx(2 / 3)
    assert answers.text_f1("Paris", ["Eiffel Tower"]) == 0.0


def test_text_match_keeps_squad_quirk_for_numbers():
    # Official SQuAD normalisation deletes the decimal point; numeric records use numeric_match instead.
    assert not answers.text_exact_match("3.0", ["3"])
    assert answers.text_exact_match("3.5", ["35"])
    assert answers.numeric_match("3.0", ["3"]) and not answers.numeric_match("3.5", ["35"])


@pytest.mark.parametrize(("pred", "ok"), [("B", True), ("(b)", True), ("B.", True), ("B) 7", False), ("7", False)])
def test_choice_match(pred, ok):
    assert answers.choice_match(pred, ["B"]) is ok


def test_nested_acceptable_values():
    expected = {
        "name": "find",
        "arguments": {
            "conditions": {
                "values": [
                    {"$nested": {"school": {"values": ["Bluebird HS"]}, "year": {"values": [2020], "may_omit": True}}}
                ]
            }
        },
    }
    assert tools.call_matches({"name": "find", "arguments": {"conditions": {"school": "bluebird hs"}}}, expected)[0]
    assert tools.call_matches(
        {"name": "find", "arguments": {"conditions": {"school": "Bluebird HS", "year": 2020}}}, expected
    )[0]
    assert not tools.call_matches({"name": "find", "arguments": {"conditions": {"year": 2020}}}, expected)[0]
    assert not tools.call_matches({"name": "find", "arguments": {"conditions": {"school": "X"}}}, expected)[0]
    assert not tools.call_matches(
        {"name": "find", "arguments": {"conditions": {"school": "Bluebird HS", "z": 1}}}, expected
    )[0]
    assert not tools.call_matches({"name": "find", "arguments": {"conditions": "Bluebird HS"}}, expected)[0]


def test_only_omittable_parameter():
    expected = {"name": "f", "arguments": {"x": {"values": [], "may_omit": True}}}
    assert tools.call_matches({"name": "f", "arguments": {}}, expected)[0]
    assert not tools.call_matches({"name": "f", "arguments": {"x": 1}}, expected)[0]


def test_null_allowed_only_for_optional_parameters():
    assert tools.check_call_schema({"name": "search", "arguments": {"query": "x", "limit": None}}, SCHEMA) == []
    assert tools.check_call_schema({"name": "search", "arguments": {"query": None}}, SCHEMA) == ["wrong_type:query"]


def test_enum_on_array_applies_to_items():
    schema = tools.tool_index(
        [{"name": "m", "parameters": {"type": "dict", "properties": {"k": {"type": "array", "enum": ["a", "b"]}}}}]
    )
    assert tools.check_call_schema({"name": "m", "arguments": {"k": ["a", "b"]}}, schema) == []
    assert tools.check_call_schema({"name": "m", "arguments": {"k": ["a", "z"]}}, schema) == ["not_in_enum:k"]
