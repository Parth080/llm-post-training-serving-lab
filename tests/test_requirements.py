"""The GPU pins are written in four places; they must agree.

requirements/*.txt are what a user installs on their own GPU machine. The Modal image
(scripts/modal_app.py), the Kaggle runner (scripts/kaggle/runner/runner.py) and the benchmark config
(configs/bench.toml) carry their own copies because each runs before the project is installed.
The values are read from the source with `ast`, so neither Modal nor a GPU stack is needed.
"""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def requirement_pins(name: str) -> set[str]:
    lines = (ROOT / "requirements" / name).read_text(encoding="utf-8").splitlines()
    return {line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")}


def module_constant(path: str, name: str):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [getattr(node, "target", None)]
        if any(isinstance(t, ast.Name) and t.id == name for t in targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found in {path}")


def test_modal_image_matches_requirements():
    assert set(module_constant("scripts/modal_app.py", "TRAIN_PINS")) == requirement_pins("train.txt")
    assert set(module_constant("scripts/modal_app.py", "VLLM_PINS")) == requirement_pins("vllm.txt")


def test_kaggle_runner_matches_requirements():
    envs = module_constant("scripts/kaggle/runner/runner.py", "ENVS")
    # The runner installs the project with its own deps into the train env, so it lists only the GPU stack.
    assert set(envs["train"]["pins"]) <= requirement_pins("train.txt")
    assert set(envs["vllm"]["pins"]) <= requirement_pins("vllm.txt")
    assert set(envs["sglang"]["pins"]) == requirement_pins("sglang.txt")


def test_benchmark_engine_pins_match_requirements():
    engines = tomllib.loads((ROOT / "configs" / "bench.toml").read_text(encoding="utf-8"))["engines"]
    assert engines["vllm"]["pip"] in requirement_pins("vllm.txt")
    assert engines["sglang"]["pip"] in requirement_pins("sglang.txt")


def test_project_pins_match_pyproject():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    deps = {d.split("#")[0].strip() for d in project["dependencies"]}
    assert deps <= requirement_pins("train.txt")  # the GPU env must not drift from the laptop env
