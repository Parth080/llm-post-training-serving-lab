"""Convert raw dataset rows into TaskRecords.

Each converter is a pure function of the raw rows, so the same pinned input always
produces the same records. Rows that cannot be converted faithfully are skipped and
counted, never patched up by guesswork.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from llm_lab.contract import MAX_CALLS, MAX_REASONING_CHARS
from llm_lab.data.sources import SourceFile
from llm_lab.data.text import fingerprint, short_hash, words
from llm_lab.records import TaskRecord
from llm_lab.verify import VERIFIER_VERSION, ModelOutput, verify
from llm_lab.verify.tools import NESTED, check_call_schema, tool_index


@dataclass
class ConvertStats:
    """Per-source counts: rows seen, records kept, and skipped rows by reason."""

    seen: int = 0
    kept: int = 0
    skipped: Counter = field(default_factory=Counter)

    def to_dict(self) -> dict:
        return {"seen": self.seen, "kept": self.kept, "skipped": dict(self.skipped)}


def _source(src: SourceFile, original_id: str) -> dict:
    return {
        "dataset": src.repo_id,
        "revision": src.revision,
        "split": src.original_split,
        "original_id": original_id,
        "license": src.license,
    }


def _record(src: SourceFile, local_id: str, **fields: Any) -> TaskRecord:
    return TaskRecord.model_validate(
        {
            "id": f"{src.key}/{local_id}",
            "source": _source(src, local_id),
            "verifier_version": VERIFIER_VERSION,
            **fields,
        }
    )


def _number(s: str) -> int | float:
    """A validated decimal string as an int when it has no fraction, else a float."""
    return int(s) if re.fullmatch(r"-?\d+", s) else float(s)


# ---------------------------------------------------------------- GSM8K

_CALC = re.compile(r"<<[^<>]*>>")


def gsm8k(rows: Iterable[dict], src: SourceFile) -> tuple[list[TaskRecord], ConvertStats]:
    """Final answer after '####'. The worked solution, minus <<calc>> annotations, becomes the reference reasoning."""
    out, st = [], ConvertStats()
    for i, row in enumerate(rows):
        st.seen += 1
        solution, sep, final = row["answer"].rpartition("####")
        final = final.strip().replace(",", "")
        if not sep or not re.fullmatch(r"-?\d+(\.\d+)?", final):
            st.skipped["unparseable_final_answer"] += 1
            continue
        reasoning = " ".join(_CALC.sub("", solution).split())
        reference = {"type": "answer", "reasoning": reasoning, "answer": _number(final)}
        if len(reasoning) > MAX_REASONING_CHARS:
            reference = None
            st.skipped["reference_too_long"] += 1  # record kept, but no SFT target
        out.append(
            _record(
                src,
                f"{i:05d}",
                task="math",
                group_id=f"gsm8k:{fingerprint(row['question'])}",
                messages=[{"role": "user", "content": row["question"].strip()}],
                expected={"kind": "answer", "match": "numeric", "values": [final]},
                reference=reference,
            )
        )
        st.kept += 1
    return out, st


# ---------------------------------------------------------------- SQuAD v2


def squad_prompt(context: str, question: str) -> str:
    """The SQuAD user turn. bench.workloads.passage_of relies on the blank line before "Question:"."""
    return f"Context:\n{context.strip()}\n\nQuestion: {question.strip()}"


def squad_v2(rows: Iterable[dict], src: SourceFile) -> tuple[list[TaskRecord], ConvertStats]:
    """Questions with no gold answers are unanswerable: the correct reply is to abstain.

    Group = Wikipedia article, so questions about one article never straddle splits.
    """
    out, st = [], ConvertStats()
    for row in rows:
        st.seen += 1
        golds = list(dict.fromkeys(t.strip() for t in row["answers"]["text"] if t.strip()))
        answerable = bool(golds)
        expected = (
            {"kind": "answer", "match": "text", "values": golds}
            if answerable
            else {"kind": "abstain", "reason": "insufficient_evidence"}
        )
        reference = (
            {"type": "answer", "answer": golds[0]}
            if answerable
            else {"type": "abstain", "reason": "insufficient_evidence"}
        )
        out.append(
            _record(
                src,
                row["id"],
                task="grounded_qa",
                group_id=f"squad2:{short_hash(row['title'])}",
                messages=[{"role": "user", "content": squad_prompt(row["context"], row["question"])}],
                expected=expected,
                answerable=answerable,
                reference=reference,
            )
        )
        st.kept += 1
    return out, st


# ---------------------------------------------------------------- MMLU (general-capability regression)

LETTERS = "ABCD"


def mmlu_regression(rows: Iterable[dict], src: SourceFile, per_subject: int) -> tuple[list[TaskRecord], ConvertStats]:
    """A fixed, stratified subset: the first `per_subject` questions of each subject in hash order."""
    st = ConvertStats()
    by_subject: dict[str, list[tuple[str, int, dict]]] = {}
    for i, row in enumerate(rows):
        st.seen += 1
        by_subject.setdefault(row["subject"], []).append((short_hash(row["question"], str(i)), i, row))
    out = []
    for subject in sorted(by_subject):
        for _, i, row in sorted(by_subject[subject])[:per_subject]:
            if len(row["choices"]) != 4:
                st.skipped["not_four_choices"] += 1
                continue
            options = "\n".join(f"{LETTERS[k]}. {c}" for k, c in enumerate(row["choices"]))
            prompt = f"{row['question'].strip()}\n{options}\nAnswer with the letter of the correct choice."
            out.append(
                _record(
                    src,
                    f"{subject}/{i:05d}",
                    task="regression",
                    group_id=f"mmlu:{subject}:{i}",
                    messages=[{"role": "user", "content": prompt}],
                    expected={"kind": "answer", "match": "choice", "values": [LETTERS[row["answer"]]]},
                )
            )
            st.kept += 1
    st.skipped["not_sampled"] = st.seen - st.kept - sum(v for k, v in st.skipped.items() if k != "not_sampled")
    return out, st


# ---------------------------------------------------------------- BFCL (tool-use benchmark, test only)


def _bfcl_value(v: Any) -> Any:
    """BFCL writes a dict argument as {field: [acceptable values]}; turn that into our $nested form."""
    if isinstance(v, dict) and v and all(isinstance(x, list) for x in v.values()):
        return {NESTED: {k: _bfcl_accept(vs) for k, vs in v.items()}}
    if isinstance(v, list):
        return [_bfcl_value(x) for x in v]
    return v


def _bfcl_accept(vals: list) -> dict:
    """BFCL marks an omittable parameter by listing "" among its acceptable values."""
    return {"values": [_bfcl_value(v) for v in vals if v != ""], "may_omit": "" in vals}


_OMIT = object()  # sentinel: leave the parameter out of the reply


def _first_valid(param: str, accept: dict, schema_index: dict, tool: str, required: set[str]) -> tuple[bool, Any]:
    """Pick a reply for one parameter that is both acceptable and schema-valid: omit if allowed, else a value.

    Top-level acceptable values are tried in order. Each is checked alone, so only errors
    about this parameter count (codes look like "wrong_type:param.field[0]"); errors for
    other required parameters, absent from the one-parameter call, are ignored.
    """
    if accept.get("may_omit") and param not in required:
        return True, _OMIT
    for v in accept["values"]:
        candidate = _canonical(v)
        errs = check_call_schema({"name": tool, "arguments": {param: candidate}}, schema_index)
        if not [e for e in errs if e.split(":", 1)[-1].split(".")[0].split("[")[0] == param]:
            return True, candidate
    return False, None


def _canonical(v: Any) -> Any:
    """One concrete value for an acceptable value, resolving `$nested` dicts.

    For a `$nested` dict this is not a search: each field takes its first acceptable value,
    and fields that are omittable (or have no values) are left out, even if the tool schema
    requires them. If that single candidate fails the schema or the verifier, `solvable_reply`
    returns None and `bfcl` drops the item as ground_truth_conflicts_schema, even if another
    combination would have passed. On the pinned BFCL revision this loses nothing: of the 19
    items dropped that way, an exhaustive search over acceptable-value combinations (omissions
    included) makes none pass. The narrow resolution is kept so data-v1 stays reproducible.
    """
    if isinstance(v, dict) and set(v) == {NESTED}:
        return {k: _canonical(a["values"][0]) for k, a in v[NESTED].items() if a["values"] and not a.get("may_omit")}
    if isinstance(v, list):
        return [_canonical(x) for x in v]
    return v


def solvable_reply(record: TaskRecord) -> dict | None:
    """A reply built from the ground truth that the verifier scores correct, or None.

    None means the item's ground truth, as resolved here, contradicts its tool schemas,
    so no reply could pass the strict schema check. See `_canonical` for the cases where
    the resolution is too narrow.
    """
    if record.expected.kind != "tool_call":
        return None
    index = tool_index(record.tools)
    calls = []
    for call in record.expected.calls:
        if call.name not in index:
            return None
        required = set(index[call.name].get("required") or [])
        args = {}
        for param, accept in call.arguments.items():
            ok, value = _first_valid(param, accept.model_dump(), index, call.name, required)
            if not ok:
                return None
            if value is not _OMIT:
                args[param] = value
        calls.append({"name": call.name, "arguments": args})
    reply = {"type": "tool_call", "calls": calls}
    verdict = verify(record, ModelOutput(json.dumps(reply)))
    return reply if verdict.correct else None


def bfcl(
    questions: Iterable[dict], answers: Iterable[dict] | None, src: SourceFile, category: str
) -> tuple[list[TaskRecord], ConvertStats]:
    """`answers=None` marks an irrelevance category: no declared tool fits, so the reply must abstain."""
    out, st = [], ConvertStats()
    truth = {a["id"]: a["ground_truth"] for a in answers} if answers is not None else None
    for q in questions:
        st.seen += 1
        if len(q["question"]) != 1:
            st.skipped["multi_turn"] += 1
            continue
        messages = [{"role": m["role"], "content": m["content"]} for m in q["question"][0]]
        if truth is None:
            expected = {"kind": "abstain", "reason": "no_suitable_tool"}
        elif q["id"] not in truth:
            st.skipped["no_ground_truth"] += 1
            continue
        else:
            calls = [
                {"name": name, "arguments": {p: _bfcl_accept(v) for p, v in args.items()}}
                for call in truth[q["id"]]
                for name, args in call.items()
            ]
            expected = {"kind": "tool_call", "calls": calls}
        try:
            record = _record(
                src,
                q["id"].replace("_", "-").lower(),
                task="tool_use",
                group_id=f"bfcl:{category}:{q['id']}",
                messages=messages,
                tools=q["function"],
                expected=expected,
            )
        except ValidationError as e:
            st.skipped[f"invalid_record:{e.errors()[0]['msg'][:70]}"] += 1
            continue
        if expected["kind"] == "tool_call" and solvable_reply(record) is None:
            st.skipped["ground_truth_conflicts_schema"] += 1
            continue
        out.append(record)
        st.kept += 1
    return out, st


# ---------------------------------------------------------------- xLAM (tool-use training)

_XLAM_TYPES = {
    "str": "string",
    "string": "string",
    "int": "integer",
    "integer": "integer",
    "float": "number",
    "number": "number",
    "bool": "boolean",
    "boolean": "boolean",
    "list": "array",
    "tuple": "array",
    "set": "array",
    "array": "array",
    "dict": "object",
    "object": "object",
    "any": "any",
}


def xlam_tool_schema(tool: dict) -> tuple[dict, list[str]]:
    """xLAM parameters are {name: {"type": "str, optional", "default": ...}}; convert to JSON Schema.

    Returns the OpenAI-style tool and the raw type strings that could not be mapped (typed "any").
    """
    props, required, unknown = {}, [], []
    for name, spec in (tool.get("parameters") or {}).items():
        raw = str(spec.get("type", "any"))
        optional = "optional" in raw.lower() or "default" in raw.lower()  # e.g. "str, default='London'"
        base = re.split(r"[\[,\s]", raw.strip(), maxsplit=1)[0].lower()
        json_type = _XLAM_TYPES.get(base)
        if json_type is None:
            unknown.append(raw)
            json_type = "any"
        props[name] = {"type": json_type, "description": spec.get("description", "")}
        if not optional and "default" not in spec:
            required.append(name)
    schema = {"type": "object", "properties": props, "required": required}
    return {
        "type": "function",
        "function": {"name": tool["name"], "description": tool.get("description", ""), "parameters": schema},
    }, unknown


def xlam(rows: Iterable[dict], src: SourceFile) -> tuple[list[TaskRecord], ConvertStats]:
    """Keep only items whose reference calls pass our schema check against their own tools (verified targets)."""
    out, st = [], ConvertStats()
    for row in rows:
        st.seen += 1
        try:
            raw_tools = json.loads(row["tools"]) if isinstance(row["tools"], str) else row["tools"]
            answers = json.loads(row["answers"]) if isinstance(row["answers"], str) else row["answers"]
        except json.JSONDecodeError:
            st.skipped["bad_json"] += 1
            continue
        converted = [xlam_tool_schema(t) for t in raw_tools]
        if any(unk for _, unk in converted):
            st.skipped["unknown_param_type"] += 1
            continue
        tools = [t for t, _ in converted]
        calls = [{"name": a["name"], "arguments": a.get("arguments") or {}} for a in answers]
        if not calls or len(calls) > MAX_CALLS:
            st.skipped["call_count"] += 1
            continue
        index = tool_index(tools)
        if any(check_call_schema(c, index) for c in calls):
            st.skipped["reference_fails_schema"] += 1
            continue
        expected = {
            "kind": "tool_call",
            "calls": [
                {"name": c["name"], "arguments": {p: {"values": [v]} for p, v in c["arguments"].items()}} for c in calls
            ],
        }
        out.append(
            _record(
                src,
                f"{int(row['id']):05d}",
                task="tool_use",
                group_id=f"xlam:{fingerprint(row['query'])}",
                messages=[{"role": "user", "content": row["query"].strip()}],
                tools=tools,
                expected=expected,
                reference={"type": "tool_call", "calls": calls},
            )
        )
        st.kept += 1
    return out, st


_IRRELEVANCE_TRIES = 20  # random tool sets tried per query before giving up on it


def xlam_irrelevance(
    records: list[TaskRecord], src: SourceFile, n: int, seed: int, max_overlap: float = 0.05
) -> tuple[list[TaskRecord], ConvertStats]:
    """Synthesise 'no suitable tool' items: a query paired with another item's unrelated tools.

    The tool set must share no tool name with the query's own tools, and the query must have
    little word overlap with the tool names and descriptions. The variant keeps the original's
    group_id, so both always land in the same split.
    """
    rng = random.Random(seed)
    st = ConvertStats()
    order = list(range(len(records)))
    rng.shuffle(order)
    out = []
    for i in order:
        if len(out) >= n:
            break
        st.seen += 1
        base = records[i]
        own = {t["function"]["name"] for t in base.tools}
        q = set(words(base.messages[-1].content))
        for _ in range(_IRRELEVANCE_TRIES):
            other = records[rng.randrange(len(records))]
            names = {t["function"]["name"] for t in other.tools}
            if names & own:
                continue
            tool_words = set(
                words(" ".join(f"{t['function']['name']} {t['function']['description']}" for t in other.tools))
            )
            if q and len(q & tool_words) / len(q) <= max_overlap:
                out.append(
                    _record(
                        src,
                        f"irrelevant/{base.id.split('/')[-1]}",
                        task="tool_use",
                        group_id=base.group_id,
                        messages=[m.model_dump() for m in base.messages],
                        tools=list(other.tools),
                        expected={"kind": "abstain", "reason": "no_suitable_tool"},
                        reference={"type": "abstain", "reason": "no_suitable_tool"},
                    )
                )
                st.kept += 1
                break
        else:
            st.skipped["no_unrelated_toolset_found"] += 1
    return out, st
