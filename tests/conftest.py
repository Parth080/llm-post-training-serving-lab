import pytest
from scripts.make_verifier_fixtures import recs

from llm_lab.records import TaskRecord


@pytest.fixture(scope="session")
def records() -> dict[str, TaskRecord]:
    return {item["id"]: TaskRecord.model_validate(item) for item in recs}
