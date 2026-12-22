"""Prompt rendering (version `prompt/1`).

Every record becomes a chat:
- a system message stating the output contract, the available tools and any
  instructions the source itself provides
- optional few-shot turns (train split only)
- the task messages

The same function renders prompts for training, evaluation and serving, so the model
sees one format everywhere.
"""

from __future__ import annotations

import json
from typing import Any

from llm_lab.records import TaskRecord

PROMPT_VERSION = "prompt/1"

SYSTEM_PROMPT = """\
Reply with exactly one JSON object and nothing else: no code fences, no text before or after it.

Use one of these shapes:
{"type": "tool_call", "calls": [{"name": "<tool name>", "arguments": {<argument>: <value>}}]}
{"type": "answer", "reasoning": "<optional short working>", "answer": <string or number>}
{"type": "abstain", "reason": "insufficient_evidence" or "no_suitable_tool"}

Rules:
- Call tools only when an available tool fits the request. Use only its declared parameters, and put one entry in "calls" per call needed.
- If the request needs a tool but none of the available tools fits, reply {"type": "abstain", "reason": "no_suitable_tool"}.
- If a context is given and it does not contain the answer, reply {"type": "abstain", "reason": "insufficient_evidence"}.
- For a question about a context, answer with the shortest span from the context.
- For a maths problem, give brief working in "reasoning" and only the final number in "answer".
- For multiple choice, answer with the letter only."""


def tool_spec(tool: dict) -> dict:
    """One rendering for every source: OpenAI-style `{"type": "function", "function": {...}}` and bare tools look alike."""
    fn = tool.get("function", tool)
    return {"name": fn["name"], "description": fn.get("description", ""), "parameters": fn.get("parameters", {})}


def system_message(record: TaskRecord) -> str:
    parts = [SYSTEM_PROMPT]
    if record.tools:
        tools = "\n".join(json.dumps(tool_spec(t), ensure_ascii=False) for t in record.tools)
        parts.append(f"Available tools:\n{tools}")
    source_system = [m.content for m in record.messages if m.role == "system"]
    if source_system:
        parts.append("Additional instructions:\n" + "\n".join(source_system))
    return "\n\n".join(parts)


_KEY_ORDER = {
    "tool_call": ("type", "calls"),
    "answer": ("type", "reasoning", "answer", "confidence"),  # working comes before the answer
    "abstain": ("type", "reason", "confidence"),
}


def reply_text(reply: dict[str, Any]) -> str:
    """Canonical JSON text of a contract reply, with keys in generation order."""
    order = _KEY_ORDER[reply["type"]]
    ordered = {k: reply[k] for k in order if k in reply}
    if reply["type"] == "tool_call":  # stored records sort keys; generation order is name, then arguments
        ordered["calls"] = [{"name": c["name"], "arguments": c["arguments"]} for c in reply["calls"]]
    return json.dumps(ordered, ensure_ascii=False)


def chat_messages(record: TaskRecord, few_shot: list[TaskRecord] | None = None) -> list[dict[str, str]]:
    """System + few-shot turns + the record's non-system messages. Few-shot examples need references."""
    msgs = [{"role": "system", "content": system_message(record)}]
    for ex in few_shot or []:
        if ex.split != "train" or ex.reference is None:
            raise ValueError(f"few-shot example {ex.id} must come from the train split and have a reference")
        msgs += [m.model_dump() for m in ex.messages if m.role != "system"]
        msgs.append({"role": "assistant", "content": reply_text(ex.reference)})
    msgs += [m.model_dump() for m in record.messages if m.role != "system"]
    return msgs
