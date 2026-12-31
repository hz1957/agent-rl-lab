"""Unit tests for the RetroNova single-step adapter pieces."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

AGENT_DIR = Path(__file__).resolve().parents[1]
DRIVER_PATH = AGENT_DIR / "dataset" / "retronova" / "run_benchmark.py"


def _load_driver():
    spec = importlib.util.spec_from_file_location("retronova_driver", DRIVER_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


driver = _load_driver()


def test_parse_final_answer_basic():
    text = 'thinking...\nFINAL ANSWER:\n[["CCO", "O=C=O"], ["CC(=O)O", "CO"], ["C=O", "CC=O"]]'
    assert driver.parse_final_answer(text) == [
        ["CCO", "O=C=O"],
        ["CC(=O)O", "CO"],
        ["C=O", "CC=O"],
    ]


def test_parse_final_answer_caps_at_three_and_supports_fences():
    text = "FINAL ANSWER:\n```json\n[['A'], ['B'], ['C'], ['D']]\n```"
    assert driver.parse_final_answer(text) == [["A"], ["B"], ["C"]]


def test_parse_final_answer_negative():
    assert driver.parse_final_answer("no marker here") is None
    assert driver.parse_final_answer("FINAL ANSWER: not json") is None
    assert driver.parse_final_answer("FINAL ANSWER: []") == []


def test_build_submission_shape():
    sub = driver.build_submission("CC=O", [["CCO", "O"], ["CC"]])
    routes = sub["routes"]
    assert len(routes) == 2
    assert routes[0]["smiles"] == "CC=O"
    react = routes[0]["children"][0]
    assert react["type"] == "reaction"
    leaves = react["children"]
    assert [le["smiles"] for le in leaves] == ["CCO", "O"]
    assert all(le["type"] == "mol" and le["in_stock"] is False for le in leaves)


def test_extract_prediction_uses_last_marker():
    msgs = [
        {"role": "assistant", "content": "FINAL ANSWER:\n[[\"A\"]]"},
        {"role": "user", "content": "more"},
        {"role": "assistant", "content": 'ok\nFINAL ANSWER:\n[["B","C"]]'},
    ]
    sets, text = driver.extract_prediction(msgs)
    assert sets == [["B", "C"]]
    assert "B" in text


def test_extract_prediction_missing():
    assert driver.extract_prediction([{"role": "assistant", "content": "hi"}]) == (None, None)


def test_prompt_loader_override(tmp_path):
    from core.prompt_loader import PromptLoader

    base = tmp_path / "messages"
    base.mkdir()
    (base / "user_kickoff.md").write_text("base {target_smiles}")
    (base / "other.md").write_text("other")
    override = tmp_path / "override.md"
    override.write_text("override {target_smiles}")
    loader = PromptLoader(str(base), overrides={"user_kickoff": str(override)})
    assert loader.render("user_kickoff", target_smiles="CC=O") == "override CC=O"
    assert loader.render("other") == "other"


def test_retronova_prompts_format():
    template = (AGENT_DIR / "prompts" / "retronova.md").read_text()
    rendered = template.format(
        target_smiles="CC=O",
        max_depth=12,
        max_iterations=16,
        precedent_recall_block="",
        reaction_ordering_block="",
    )
    assert "CC=O" in rendered
    assert "FINAL ANSWER:" in rendered


def test_final_answer_marker_stops_loop(monkeypatch):
    import tempfile

    import core.agent as agent_mod
    from core import build_agent
    from tests.test_agent_e2e_loop import _FakeLLMClient, _make_config

    monkeypatch.setattr(
        agent_mod.RetrosynthesisAgent, "_prefetch_disconnections",
        lambda self, msgs, tgt: None,
    )
    with tempfile.TemporaryDirectory() as td:
        config = _make_config(td)
        config["agent"]["final_answer_marker"] = "FINAL ANSWER:"
        ag = build_agent(config)
        ag.llm = _FakeLLMClient([
            ("reasoning...\nFINAL ANSWER:\n[[\"CCO\"]]", [], "stop"),
        ])
        result = ag.run("CC=O")
        assert result["iterations"] == 1
        assert result["bail_reason"] is None
        assert result["messages"][-1]["content"].endswith('[["CCO"]]')
