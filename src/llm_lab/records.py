"""Canonical task record shared by every dataset slice (schema `task-record/1`).

One record = one prompt plus what a correct reply looks like. Records are immutable
and validated on load, so a malformed dataset row fails loudly during data prep
rather than silently during training or evaluation.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from llm_lab.contract import ABSTAIN_REASONS

RECORD_SCHEMA_VERSION = "task-record/1"

Task = Literal["tool_use", "math", "grounded_qa", "regression"]
Split = Literal["train", "validation", "test", "regression"]


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Message(_Frozen):
    role: Literal["system", "user", "assistant", "tool"]
    content: str


class SourceRef(_Frozen):
    dataset: str  # e.g. "openai/gsm8k"
    revision: str  # pinned commit or version tag
    split: str  # split in the original dataset
    original_id: str
    license: str


class AcceptableValues(_Frozen):
    """Values a parameter may take. A value may be `{"$nested": {field: AcceptableValues}}` for dicts."""

    values: list[Any] = Field(default_factory=list)
    may_omit: bool = False

    @model_validator(mode="after")
    def _something_acceptable(self) -> AcceptableValues:
        if not self.values and not self.may_omit:
            raise ValueError("a parameter needs acceptable values or may_omit")
        return self


class ExpectedCall(_Frozen):
    name: str
    arguments: dict[str, AcceptableValues]


class ExpectToolCalls(_Frozen):
    kind: Literal["tool_call"] = "tool_call"
    calls: list[ExpectedCall] = Field(min_length=1)


class ExpectAnswer(_Frozen):
    kind: Literal["answer"] = "answer"
    match: Literal["numeric", "text", "choice"]
    values: list[str | int | float] = Field(min_length=1)


class ExpectAbstain(_Frozen):
    kind: Literal["abstain"] = "abstain"
    # The reason a good abstention would give. The verifier records whether a reply's reason
    # matches but does not grade it.
    reason: Literal[ABSTAIN_REASONS]  # type: ignore[valid-type]


Expected = Annotated[ExpectToolCalls | ExpectAnswer | ExpectAbstain, Field(discriminator="kind")]


class TaskRecord(_Frozen):
    schema_version: Literal["task-record/1"] = RECORD_SCHEMA_VERSION
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_.:/-]{2,199}$")
    task: Task
    source: SourceRef
    group_id: str = Field(min_length=1)  # items sharing a group always land in the same split
    split: Split | None = None
    messages: list[Message] = Field(min_length=1)
    tools: list[dict[str, Any]] = Field(default_factory=list)
    expected: Expected
    answerable: bool | None = None
    verifier_version: str
    # A known-good reply in contract form (e.g. GSM8K's worked solution), used to build SFT
    # targets. Every target is re-checked with the verifier before training uses it.
    reference: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _consistent(self) -> TaskRecord:
        if self.messages[-1].role != "user":
            raise ValueError("last prompt message must be from the user")
        if self.task == "tool_use" and not self.tools and self.expected.kind != "abstain":
            raise ValueError("tool_use records must declare tools (unless the right reply is to abstain)")
        if self.task == "grounded_qa" and self.answerable is None:
            raise ValueError("grounded_qa records must set answerable")
        if self.answerable is not None and (self.answerable != (self.expected.kind != "abstain")):
            raise ValueError("answerable must be False exactly when the expected reply is an abstention")
        if self.expected.kind == "tool_call":
            declared = {t.get("function", t).get("name") for t in self.tools}
            missing = [c.name for c in self.expected.calls if c.name not in declared]
            if missing:
                raise ValueError(f"expected calls use undeclared tools: {missing}")
        return self


def read_records(path: str | Path) -> Iterator[TaskRecord]:
    """Stream and validate records from a JSONL file. Errors name the file and line."""
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield TaskRecord.model_validate_json(line)
                except ValueError as e:
                    raise ValueError(f"{path}:{line_no}: {e}") from e


def write_records(path: str | Path, records: list[TaskRecord]) -> None:
    """Write records as JSONL with sorted keys, so equal records give byte-identical files."""
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r.model_dump(mode="json"), ensure_ascii=False, sort_keys=True) + "\n")
