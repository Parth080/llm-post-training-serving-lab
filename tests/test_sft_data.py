"""Chat rendering and assistant-only labels, with the real Qwen3 tokenizer.

The tokenizer (~11 MB) comes from the Hugging Face cache or is downloaded once. The
tests are skipped, not failed, when it can't be fetched (e.g. offline).
"""

import json

import pytest

from llm_lab import prompts, sft_data
from llm_lab.records import TaskRecord

MODEL, REVISION = "Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    except OSError as e:  # no network and no cache
        pytest.skip(f"tokenizer unavailable: {e}")


SRC = {"dataset": "synthetic", "revision": "v1", "split": "train", "original_id": "x", "license": "CC0-1.0"}
WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Weather for a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}


def make(rid="xlam/00001", split="train", **kw) -> TaskRecord:
    base = {
        "id": rid,
        "task": "tool_use",
        "source": SRC,
        "group_id": rid,
        "split": split,
        "messages": [{"role": "user", "content": "Weather in Oslo?"}],
        "tools": [WEATHER],
        "expected": {
            "kind": "tool_call",
            "calls": [{"name": "get_weather", "arguments": {"city": {"values": ["Oslo"]}}}],
        },
        "reference": {"type": "tool_call", "calls": [{"name": "get_weather", "arguments": {"city": "Oslo"}}]},
        "verifier_version": "verifier/1",
    }
    return TaskRecord.model_validate({**base, **kw})


def test_prompt_matches_inference_format(tok):
    r = make()
    text = sft_data.render_prompt(tok, r)
    assert text.startswith("<|im_start|>system\nReply with exactly one JSON object")
    assert '"name": "get_weather"' in text  # tools rendered in the system message
    assert text.endswith("<|im_start|>user\nWeather in Oslo?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_labels_cover_exactly_the_reply_and_end_token(tok):
    r = make()
    ex = sft_data.tokenize_record(tok, r, max_length=4096)
    assert isinstance(ex, sft_data.TokenizedExample)
    labeled = [t for t in ex.labels if t != sft_data.IGNORE]
    assert tok.decode(labeled) == prompts.reply_text(r.reference) + "<|im_end|>"
    assert labeled[-1] == tok.convert_tokens_to_ids("<|im_end|>")
    # Prompt tokens come first and are all masked; nothing after the first labeled token is masked.
    first = next(i for i, t in enumerate(ex.labels) if t != sft_data.IGNORE)
    assert all(t == sft_data.IGNORE for t in ex.labels[:first])
    assert all(t != sft_data.IGNORE for t in ex.labels[first:])
    assert "system" in tok.decode(ex.input_ids[:first]) and "Weather in Oslo?" in tok.decode(ex.input_ids[:first])


def test_training_text_equals_template_rendering_of_full_chat(tok):
    r = make()
    ex = sft_data.tokenize_record(tok, r, max_length=4096)
    full = tok.apply_chat_template(
        prompts.chat_messages(r) + [{"role": "assistant", "content": prompts.reply_text(r.reference)}],
        tokenize=False,
        enable_thinking=False,
    )
    assert tok.decode(ex.input_ids) + "\n" == full


def test_collate_pads_with_masked_labels(tok):
    a = sft_data.tokenize_record(tok, make(), 4096)
    b = sft_data.tokenize_record(
        tok, make(messages=[{"role": "user", "content": "Weather in Oslo right now, please?"}]), 4096
    )
    batch = sft_data.collate([a, b], tok.pad_token_id)
    short = 0 if len(a.input_ids) < len(b.input_ids) else 1
    n = min(len(a.input_ids), len(b.input_ids))
    assert len({len(row) for row in batch["input_ids"]}) == 1
    assert batch["attention_mask"][short][n:] == [0] * (len(batch["input_ids"][0]) - n)
    assert batch["labels"][short][n:] == [sft_data.IGNORE] * (len(batch["input_ids"][0]) - n)
    assert all(t == tok.pad_token_id for t in batch["input_ids"][short][n:])
    assert tok.pad_token_id != tok.convert_tokens_to_ids("<|im_end|>")  # padding is never mistaken for end-of-turn


@pytest.mark.parametrize(
    ("record_kwargs", "reason"),
    [
        ({"split": "test"}, "not_a_training_split"),
        ({"split": "regression"}, "not_a_training_split"),
        ({"reference": None}, "no_reference"),
        (
            {"reference": {"type": "tool_call", "calls": [{"name": "get_weather", "arguments": {"city": "Rome"}}]}},
            "reference_fails_verifier",
        ),
    ],
)
def test_unsafe_examples_are_refused(tok, record_kwargs, reason):
    assert sft_data.tokenize_record(tok, make(**record_kwargs), 4096) == reason


def test_over_long_examples_are_dropped_not_truncated(tok):
    r = make()
    n = len(sft_data.tokenize_record(tok, r, 4096).input_ids)
    assert isinstance(sft_data.tokenize_record(tok, r, n), sft_data.TokenizedExample)
    assert sft_data.tokenize_record(tok, r, n - 1) == "too_long"


def test_source_system_message_is_merged_and_assistant_history_kept(tok):
    r = make(
        messages=[
            {"role": "system", "content": "Prefer metric units."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": "Weather in Oslo?"},
        ]
    )
    msgs = prompts.chat_messages(r)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[0]["content"].endswith("Additional instructions:\nPrefer metric units.")


def test_few_shot_only_from_train_split(tok):
    shot = make(rid="xlam/00002")
    msgs = prompts.chat_messages(make(), few_shot=[shot])
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert json.loads(msgs[2]["content"]) == shot.reference
    with pytest.raises(ValueError, match="train split"):
        prompts.chat_messages(make(), few_shot=[make(rid="bfcl-simple/x", split="test")])


def test_reasoning_key_comes_before_answer():
    text = prompts.reply_text({"answer": 72, "type": "answer", "reasoning": "48 + 24 = 72"})
    assert text == '{"type": "answer", "reasoning": "48 + 24 = 72", "answer": 72}'


def test_tool_call_keys_in_generation_order():
    text = prompts.reply_text({"calls": [{"arguments": {"b": 1, "a": 2}, "name": "f"}], "type": "tool_call"})
    assert text == '{"type": "tool_call", "calls": [{"name": "f", "arguments": {"b": 1, "a": 2}}]}'
