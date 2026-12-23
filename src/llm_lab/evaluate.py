"""Engine-agnostic evaluation loop.

`run_eval` renders each record with the shared prompt, asks a generate function for
greedy completions, verifies every output, and returns one row per example. The
engine (vLLM offline, an HTTP server, a fake in tests) only has to map token-id
prompts to text outputs.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from llm_lab.prompts import PROMPT_VERSION, chat_messages
from llm_lab.records import TaskRecord
from llm_lab.verify import VERIFIER_VERSION, ModelOutput, verify


@dataclass(frozen=True)
class Generation:
    """One completion from the engine. Timings are optional; offline engines may not report them."""

    text: str
    finish_reason: str | None
    output_tokens: int
    latency_s: float | None = None
    ttft_s: float | None = None


# Maps a batch of token-id prompts to one Generation each, in the same order.
GenerateFn = Callable[[list[list[int]]], list[Generation]]


def _matches(r: TaskRecord, task: str, f: dict) -> bool:
    """Whether a train record with a reference fits one few-shot filter (source, kind, optional answerable)."""
    return (
        r.split == "train"
        and r.reference is not None
        and r.task == task
        and r.id.split("/")[0] == f["source"]
        and r.expected.kind == f["kind"]
        and (f.get("answerable") is None or r.answerable == f["answerable"])
    )


def select_few_shot(train: list[TaskRecord], per_task: dict[str, list[dict]], seed: int) -> dict[str, list[TaskRecord]]:
    """Deterministic few-shot examples from the train split only.

    `per_task` maps a task to filters, e.g. {"tool_use": [{"source": "xlam", "kind": "tool_call"},
    {"source": "xlam", "kind": "abstain"}]}. One example is picked per filter, then the order is shuffled.
    """
    out: dict[str, list[TaskRecord]] = {}
    for task, filters in per_task.items():
        picks: list[TaskRecord] = []
        for f in filters:
            pool = sorted(
                (r for r in train if _matches(r, task, f) and r not in picks),
                key=lambda r: hashlib.sha256(f"{seed}:{r.id}".encode()).hexdigest(),
            )
            if not pool:
                raise ValueError(f"no few-shot candidates for {task} {f}")
            picks.append(pool[0])
        random.Random(seed).shuffle(picks)
        out[task] = picks
    return out


def build_prompts(
    tokenizer: Any,
    records: list[TaskRecord],
    few_shot: dict[str, list[TaskRecord]] | None,
) -> list[list[int]]:
    """Token ids of each record's prompt, with its task's few-shot examples (if any) prepended."""
    prompts = []
    for r in records:
        shots = (few_shot or {}).get(r.task)
        text = tokenizer.apply_chat_template(
            chat_messages(r, shots), tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        prompts.append(tokenizer(text, add_special_tokens=False)["input_ids"])
    return prompts


def run_eval(
    records: list[TaskRecord],
    prompts: list[list[int]],
    generate: GenerateFn,
    *,
    max_prompt_tokens: int,
    run_id: str,
    mode: str,
) -> list[dict]:
    """One row per record. Prompts longer than `max_prompt_tokens` get outcome "skipped" (kept in denominators)."""
    leaked = [r.id for r in records if r.split == "train"]
    if leaked:
        raise ValueError(f"refusing to evaluate on train-split records: {leaked[:3]}")
    runnable = [i for i, p in enumerate(prompts) if len(p) <= max_prompt_tokens]
    gens = dict(zip(runnable, generate([prompts[i] for i in runnable]), strict=True))
    rows = []
    for i, r in enumerate(records):
        base = {
            "run_id": run_id,
            "id": r.id,
            "source": r.id.split("/")[0],
            "task": r.task,
            "mode": mode,
            "expected_kind": r.expected.kind,
            "answerable": r.answerable,
            "prompt_tokens": len(prompts[i]),
            "prompt_version": PROMPT_VERSION,
            "verifier_version": VERIFIER_VERSION,
        }
        if i not in gens:
            rows.append(
                {
                    **base,
                    "outcome": "skipped",
                    "skip_reason": "prompt_too_long",
                    "correct": False,
                    "parse_ok": False,
                    "schema_ok": False,
                    "kind": None,
                }
            )
            continue
        g = gens[i]
        v = verify(r, ModelOutput(g.text, finish_reason=g.finish_reason))
        rows.append(
            {
                **base,
                "output": g.text,
                "finish_reason": g.finish_reason,
                "output_tokens": g.output_tokens,
                "latency_s": g.latency_s,
                "ttft_s": g.ttft_s,
                "outcome": v.outcome,
                "correct": v.correct,
                "parse_ok": v.parse_ok,
                "schema_ok": v.schema_ok,
                "kind": v.kind,
                "parse_error": v.parse_error,
                "schema_errors": v.schema_errors,
                "truncated": v.details.get("truncated", False),
                "f1": v.details.get("f1"),
                "argument_problems": v.details.get("argument_problems"),
            }
        )
    return rows


def write_jsonl(path: str, rows: list[dict]) -> None:
    """Write one JSON object per line (UTF-8, non-ASCII kept as is)."""
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
