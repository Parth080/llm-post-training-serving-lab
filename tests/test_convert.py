"""Converters on small synthetic rows shaped like the real sources."""

import json

from llm_lab.data import convert
from llm_lab.data.sources import SOURCE_BY_KEY
from llm_lab.verify import ModelOutput, verify


def test_gsm8k_final_answer_and_reasoning():
    rows = [
        {"question": "Ann has 2 bags of 3 apples. How many?", "answer": "2*3=<<2*3=6>>6 apples.\n#### 6"},
        {"question": "Big number?", "answer": "It is large.\n#### 1,200"},
        {"question": "Broken", "answer": "no final marker"},
    ]
    recs, st = convert.gsm8k(rows, SOURCE_BY_KEY["gsm8k-train"])
    assert st.to_dict() == {"seen": 3, "kept": 2, "skipped": {"unparseable_final_answer": 1}}
    assert recs[0].reference == {"type": "answer", "reasoning": "2*3=6 apples.", "answer": 6}
    assert recs[1].expected.values == ["1200"]
    for r in recs:  # every reference reply must verify as correct
        assert verify(r, ModelOutput(json.dumps(r.reference))).correct


def test_squad_unanswerable_becomes_abstention_and_groups_by_article():
    rows = [
        {
            "id": "a1",
            "title": "Paris",
            "context": "Paris is in France.",
            "question": "Where is Paris?",
            "answers": {"text": ["France", "France"], "answer_start": [12, 12]},
        },
        {
            "id": "a2",
            "title": "Paris",
            "context": "Paris is in France.",
            "question": "Who founded Paris?",
            "answers": {"text": [], "answer_start": []},
        },
    ]
    recs, _ = convert.squad_v2(rows, SOURCE_BY_KEY["squad2-train"])
    assert recs[0].expected.values == ["France"] and recs[0].answerable is True
    assert recs[1].expected.kind == "abstain" and recs[1].answerable is False
    assert recs[0].group_id == recs[1].group_id
    for r in recs:
        assert verify(r, ModelOutput(json.dumps(r.reference))).correct


def test_bfcl_optional_nested_and_irrelevance():
    fn = {
        "name": "find",
        "parameters": {
            "type": "dict",
            "required": ["q"],
            "properties": {
                "q": {"type": "string"},
                "filters": {"type": "dict", "properties": {"lang": {"type": "string"}}},
                "limit": {"type": "integer", "default": None},
            },
        },
    }
    q = [{"id": "simple_1", "question": [[{"role": "user", "content": "Find cats in English"}]], "function": [fn]}]
    a = [
        {
            "id": "simple_1",
            "ground_truth": [{"find": {"q": ["cats"], "filters": [{"lang": ["en", "english"]}], "limit": ["", None]}}],
        }
    ]
    recs, st = convert.bfcl(q, a, SOURCE_BY_KEY["bfcl-simple"], "simple")
    assert st.kept == 1
    call = recs[0].expected.calls[0]
    assert call.arguments["limit"].may_omit
    assert call.arguments["filters"].values == [{"$nested": {"lang": {"values": ["en", "english"], "may_omit": False}}}]
    reply = {
        "type": "tool_call",
        "calls": [{"name": "find", "arguments": {"q": "Cats", "filters": {"lang": "English"}}}],
    }
    assert verify(recs[0], ModelOutput(json.dumps(reply))).correct

    irr, _ = convert.bfcl(q, None, SOURCE_BY_KEY["bfcl-irrelevance"], "irrelevance")
    assert irr[0].expected.kind == "abstain" and irr[0].expected.reason == "no_suitable_tool"


def test_bfcl_drops_items_whose_truth_contradicts_schema():
    fn = {"name": "f", "parameters": {"type": "dict", "required": ["n"], "properties": {"n": {"type": "integer"}}}}
    q = [{"id": "simple_2", "question": [[{"role": "user", "content": "x"}]], "function": [fn]}]
    a = [{"id": "simple_2", "ground_truth": [{"f": {"n": ["seven"]}}]}]
    recs, st = convert.bfcl(q, a, SOURCE_BY_KEY["bfcl-simple"], "simple")
    assert recs == [] and st.skipped == {"ground_truth_conflicts_schema": 1}


XLAM_ROW = {
    "id": 7,
    "query": "What's the weather in Oslo tomorrow?",
    "tools": json.dumps(
        [
            {
                "name": "forecast",
                "description": "Weather forecast",
                "parameters": {
                    "city": {"type": "str", "description": "City"},
                    "days": {"type": "int, optional", "default": 1},
                },
            }
        ]
    ),
    "answers": json.dumps([{"name": "forecast", "arguments": {"city": "Oslo", "days": 1}}]),
}


def test_xlam_schema_conversion_and_verified_reference():
    recs, st = convert.xlam([XLAM_ROW], SOURCE_BY_KEY["xlam"])
    assert st.kept == 1
    params = recs[0].tools[0]["function"]["parameters"]
    assert params["required"] == ["city"]
    assert params["properties"]["days"]["type"] == "integer"
    assert verify(recs[0], ModelOutput(json.dumps(recs[0].reference))).correct


def test_xlam_rejects_reference_that_fails_its_own_schema():
    bad = {**XLAM_ROW, "answers": json.dumps([{"name": "forecast", "arguments": {"city": "Oslo", "days": "one"}}])}
    recs, st = convert.xlam([bad], SOURCE_BY_KEY["xlam"])
    assert recs == [] and st.skipped == {"reference_fails_schema": 1}


def test_xlam_irrelevance_uses_unrelated_tools_and_keeps_group():
    other = {
        **XLAM_ROW,
        "id": 8,
        "query": "Convert 5 euros to dollars",
        "tools": json.dumps(
            [{"name": "fx_convert", "description": "Currency conversion", "parameters": {"amount": {"type": "float"}}}]
        ),
        "answers": json.dumps([{"name": "fx_convert", "arguments": {"amount": 5.0}}]),
    }
    base, _ = convert.xlam([XLAM_ROW, other], SOURCE_BY_KEY["xlam"])
    irr, st = convert.xlam_irrelevance(base, SOURCE_BY_KEY["xlam"], n=2, seed=0)
    assert st.kept == 2
    by_query = {r.messages[-1].content: r for r in irr}
    weather = by_query["What's the weather in Oslo tomorrow?"]
    assert weather.tools[0]["function"]["name"] == "fx_convert"
    assert weather.group_id == base[0].group_id
    assert weather.expected.kind == "abstain"


def test_xlam_default_inside_type_string_means_optional():
    tool, unknown = convert.xlam_tool_schema(
        {"name": "t", "parameters": {"user": {"type": "str, default='elonmusk'"}, "n": {"type": "int"}}}
    )
    assert unknown == [] and tool["function"]["parameters"]["required"] == ["n"]
