"""GRPO reward (version `rewards/1`): independent checks, combined with weights that can't be gamed.

Each rollout is graded by the verifier, then scored from separate components:

    format           1 if the reply is one valid JSON object that follows the contract and tool schemas
    correct          1 if the verifier marks it correct: right answer, right call, or an abstention
                     where one is expected (either allowed reason counts; the reason is not graded)
    false_refusal    1 if it abstained where an answer or call was possible
    hallucination    1 if it answered or called a tool where it should have abstained

    reward = W_FORMAT * format + W_CORRECT * correct - W_FALSE_REFUSAL * false_refusal - W_HALLUCINATION * hallucination

With the default weights:
    correct answer / call / expected abstention    1.00
    valid JSON, wrong answer or call                0.15
    valid JSON that breaks the schema               0.00
    broken JSON (or cut off)                        0.00
    refusing an answerable prompt                  -0.05  (below a wrong attempt, so "always refuse" can't pay)
    hallucinating on an unanswerable prompt        -0.35  (the worst outcome)

So format alone never earns more than 0.15, and a policy that always refuses scores
below one that tries honestly (see tests/test_rewards.py). Every rollout's breakdown is
returned so it can be logged.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from llm_lab.records import TaskRecord
from llm_lab.verify import ModelOutput, verify

REWARDS_VERSION = "rewards/1"
W_FORMAT = 0.15
W_CORRECT = 0.85
W_FALSE_REFUSAL = 0.20
W_HALLUCINATION = 0.50


@dataclass(frozen=True)
class RewardBreakdown:
    """The reward and the 0/1 components it was computed from, for logging each rollout."""

    total: float
    format: int
    correct: int
    false_refusal: int
    hallucination: int
    outcome: str
    rewards_version: str = REWARDS_VERSION

    def to_dict(self) -> dict:
        return asdict(self)


def score(
    record: TaskRecord,
    completion: str,
    finish_reason: str | None = None,
    *,
    w_false_refusal: float = W_FALSE_REFUSAL,
) -> RewardBreakdown:
    """Reward one completion. `w_false_refusal` overrides the false-refusal penalty for ablations."""
    v = verify(record, ModelOutput(completion, finish_reason=finish_reason))
    fmt = int(v.parse_ok and v.schema_ok)
    correct = int(v.correct)
    false_refusal = int(v.outcome == "false_refusal")
    hallucination = int(v.outcome == "missed_abstention")
    total = W_FORMAT * fmt + W_CORRECT * correct - w_false_refusal * false_refusal - W_HALLUCINATION * hallucination
    return RewardBreakdown(round(total, 4), fmt, correct, false_refusal, hallucination, v.outcome)
