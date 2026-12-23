"""Turn records into tokenised SFT examples with assistant-only labels.

The prompt is rendered with the model's chat template and `add_generation_prompt=True`,
exactly as at inference. The completion is the reference reply plus the end-of-turn
token. Prompt and completion are tokenised separately and concatenated, matching how
a server tokenises a prompt and then generates. Labels are -100 on every prompt and
padding token, so loss falls only on the reply and its end token.

Over-long examples are dropped, never truncated: cutting the prompt changes the task,
and cutting the reply teaches the model to stop mid-JSON.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from llm_lab.prompts import chat_messages, reply_text
from llm_lab.records import TaskRecord
from llm_lab.verify import ModelOutput, verify

IGNORE = -100  # label value the cross-entropy loss skips (PyTorch's ignore_index default)


@dataclass
class TokenizedExample:
    """One training example: prompt + completion token ids, with labels masked on the prompt."""

    id: str
    input_ids: list[int]
    labels: list[int]

    @property
    def n_prompt(self) -> int:
        return sum(1 for x in self.labels if x == IGNORE)

    @property
    def n_completion(self) -> int:
        return len(self.labels) - self.n_prompt


def _index_percentile(xs: list[int], q: float) -> int:
    """The sorted element at index floor(q * n), clamped to the last one; 0 for no data.

    A summary of token lengths for the run log, not a benchmark statistic. When q * n is a
    whole number it is one rank above the nearest-rank percentile used in bench.stats, and
    the same otherwise. It is kept so recorded SFT data summaries stay reproducible.
    """
    return sorted(xs)[min(len(xs) - 1, int(q * len(xs)))] if xs else 0


@dataclass
class BuildStats:
    """Counts and token-length summaries for one `build` call."""

    seen: int = 0
    kept: int = 0
    skipped: Counter = field(default_factory=Counter)
    prompt_tokens: list[int] = field(default_factory=list)
    completion_tokens: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        pct = _index_percentile
        return {
            "seen": self.seen,
            "kept": self.kept,
            "skipped": dict(self.skipped),
            "prompt_tokens": {
                "p50": pct(self.prompt_tokens, 0.5),
                "p95": pct(self.prompt_tokens, 0.95),
                "max": max(self.prompt_tokens, default=0),
            },
            "completion_tokens": {
                "p50": pct(self.completion_tokens, 0.5),
                "p95": pct(self.completion_tokens, 0.95),
                "max": max(self.completion_tokens, default=0),
            },
        }


def render_prompt(tokenizer: Any, record: TaskRecord, few_shot: list[TaskRecord] | None = None) -> str:
    """The prompt text exactly as served: chat template, generation prompt, thinking disabled."""
    return tokenizer.apply_chat_template(
        chat_messages(record, few_shot), tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def tokenize_record(tokenizer: Any, record: TaskRecord, max_length: int) -> TokenizedExample | str:
    """A TokenizedExample, or a skip reason (a string counted in BuildStats.skipped)."""
    if record.reference is None:
        return "no_reference"
    if record.split not in ("train", "validation"):
        return "not_a_training_split"  # eval data never becomes a training example
    target = reply_text(record.reference)
    if not verify(record, ModelOutput(target)).correct:
        return "reference_fails_verifier"
    prompt_ids = tokenizer(render_prompt(tokenizer, record), add_special_tokens=False)["input_ids"]
    # Qwen3's eos_token is <|im_end|>, the chat template's end-of-turn token (checked on the pinned
    # tokenizer, and asserted in tests/test_sft_data.py), so the model learns to close its turn.
    completion_ids = tokenizer(target, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    if len(prompt_ids) + len(completion_ids) > max_length:
        return "too_long"
    return TokenizedExample(record.id, prompt_ids + completion_ids, [IGNORE] * len(prompt_ids) + completion_ids)


def build(tokenizer: Any, records: list[TaskRecord], max_length: int) -> tuple[list[TokenizedExample], BuildStats]:
    """Tokenise every record that qualifies; the rest are counted by skip reason."""
    out, st = [], BuildStats()
    for r in records:
        st.seen += 1
        ex = tokenize_record(tokenizer, r, max_length)
        if isinstance(ex, str):
            st.skipped[ex] += 1
            continue
        out.append(ex)
        st.kept += 1
        st.prompt_tokens.append(ex.n_prompt)
        st.completion_tokens.append(ex.n_completion)
    return out, st


def collate(examples: list[TokenizedExample], pad_token_id: int) -> dict[str, list[list[int]]]:
    """Right-pad a batch. Padding gets attention 0 and label -100."""
    width = max(len(e.input_ids) for e in examples)
    batch: dict[str, list[list[int]]] = {"input_ids": [], "attention_mask": [], "labels": []}
    for e in examples:
        pad = width - len(e.input_ids)
        batch["input_ids"].append(e.input_ids + [pad_token_id] * pad)
        batch["attention_mask"].append([1] * len(e.input_ids) + [0] * pad)
        batch["labels"].append(e.labels + [IGNORE] * pad)
    return batch
