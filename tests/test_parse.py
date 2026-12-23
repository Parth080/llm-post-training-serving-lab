import pytest

from llm_lab.verify.parse import MAX_CHARS, MAX_DEPTH, parse_strict


@pytest.mark.parametrize(
    ("text", "error"),
    [
        (None, "empty"),
        ("   \n", "empty"),
        ('{"a": 1} extra', "trailing_text"),
        ('{"a": 1}{"a": 2}', "trailing_text"),
        ('Sure! {"a": 1}', "leading_text"),
        ('```json\n{"a": 1}\n```', "code_fence"),
        ('<think>x</think>{"a": 1}', "think_block"),
        ('{"a": 1, "a": 2}', "duplicate_key"),
        ('{"outer": {"a": 1, "a": 2}}', "duplicate_key"),
        ('{"a": NaN}', "non_finite_number"),
        ('{"a": -Infinity}', "non_finite_number"),
        ('{"a": 1e999}', "non_finite_number"),  # float literal that overflows to inf
        ("[-1.5e400]", "non_finite_number"),
        ("{'a': 1}", "invalid_json"),
        ('{"a": 1,}', "invalid_json"),
        ('{"a": "unterminated', "invalid_json"),
    ],
)
def test_rejects(text, error):
    r = parse_strict(text)
    assert not r.ok and r.error == error


def test_accepts_single_value_with_surrounding_whitespace():
    r = parse_strict('\n  {"a": [1, 2.5, "ü", null, true]}  \n')
    assert r.ok and r.value == {"a": [1, 2.5, "ü", None, True]}


def test_too_long_is_rejected_before_parsing():
    r = parse_strict('{"a": "' + "x" * MAX_CHARS + '"}')
    assert r.error == "too_long"


def test_pathological_nesting_does_not_crash():
    assert parse_strict("[" * 5000 + "]" * 5000).error == "too_deep"


def test_depth_limit_boundary():
    assert parse_strict("[" * MAX_DEPTH + "]" * MAX_DEPTH).ok
    assert parse_strict("[" * (MAX_DEPTH + 1) + "]" * (MAX_DEPTH + 1)).error == "too_deep"


def test_large_finite_floats_are_accepted():
    r = parse_strict('{"a": 1.7e308, "b": -2.5e-300}')
    assert r.ok and r.value == {"a": 1.7e308, "b": -2.5e-300}


def test_huge_integer_is_rejected_not_raised():
    assert parse_strict('{"a": ' + "9" * 5000 + "}").error == "number_too_large"


def test_unsafe_text_is_just_data():
    r = parse_strict('{"cmd": "$(rm -rf /)", "code": "__import__(\'os\')"}')
    assert r.ok and r.value["cmd"] == "$(rm -rf /)"
