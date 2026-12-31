"""Agent loop consumes structured environment metadata instead of tool names."""
from __future__ import annotations

import json
import os
import tempfile

import pytest


class _ScriptedLLM:
    def __init__(self, script):
        self._script = list(script)
        self.call_count = 0
        self.model = "fake/model"
        self.max_tokens = 1024
        self.temperature = 0.0

    def chat_with_tools(self, messages, tools=None):
        if self.call_count >= len(self._script):
            raise AssertionError("agent did not terminate before script ran out")
        out = self._script[self.call_count]
        self.call_count += 1
        return out

    def chat(self, messages, tools=None):
        return {"choices": [{"message": {"content": "{}"}}]}

    def chat_with_override(self, *a, **kw):
        return self.chat(a[0] if a else kw.get("messages"))


def _tc(call_id, name, arguments):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def _config(tmpdir):
    return {
        "llm": {"base_url": "http://localhost:0", "model": "fake", "max_tokens": 1024},
        "agent": {
            "max_depth": 4,
            "max_iterations": 8,
            "iteration_billable_tools": [],
            "stop_after_distinct_routes": 1,
            "tool_timeout_s": 5,
            "wallclock_s": 60,
            "auto_finish_after_saved": None,
        },
        "scratchpad": {"max_routes": 5},
        "prompts": {
            "core": "prompts/core.md",
            "sections_dir": "prompts/sections",
            "messages_dir": "prompts/messages",
        },
        "result_store": {"dir": tmpdir + "/_session_{session}"},
        "postprocess": {"enabled": False},
        "neural_retro": {"enabled": False},
        "verifier": {"enabled": False},
        "templates": {"dataset_dir": None},
        "stocks": {},
        "precedent_recall": {"enabled": False},
    }


def _build_agent(monkeypatch, script, tool):
    import core.agent as agent_mod
    from core import build_agent

    monkeypatch.setattr(
        agent_mod.RetrosynthesisAgent,
        "_prefetch_disconnections",
        lambda self, msgs, tgt: None,
    )
    with tempfile.TemporaryDirectory() as td:
        ag = build_agent(_config(td))
        ag.tools.register(tool)
        ag.llm = _ScriptedLLM(script)
        return ag


def test_concurrent_tools_expose_structured_result_metadata():
    from services.concurrent_tools import execute_tools_concurrent
    from tools.base import Tool, ToolRegistry

    class Probe(Tool):
        name = "arbitrary_probe"
        description = "probe"
        parameters = {"type": "object", "properties": {}}

        def execute(self, **kw):
            return json.dumps({
                "buyable": True,
                "results": [{"smiles": "CCO", "buyable": True}],
                "termination_recommended": True,
            })

    reg = ToolRegistry(scope="env")
    reg.register(Probe())
    out = execute_tools_concurrent(
        reg, [_tc("c1", "arbitrary_probe", {})], tool_timeout_s=5
    )
    assert len(out) == 1
    assert out[0]["metadata"]["buyable"] is True
    assert out[0]["metadata"]["buyability_rows"] == [
        {"smiles": "CCO", "buyable": True}
    ]
    assert out[0]["status"] == "ok"
    assert out[0]["termination_recommended"] is True


def test_agent_tracks_buyability_from_metadata_not_tool_name(monkeypatch):
    from tools.base import Tool

    class Probe(Tool):
        name = "mystery_environment_tool"
        description = "probe"
        parameters = {"type": "object", "properties": {"smiles": {"type": "string"}}}

        def execute(self, **kw):
            return json.dumps({
                "buyable": True,
                "results": [{"smiles": kw["smiles"], "buyable": True}],
                "termination_recommended": True,
            })

    ag = _build_agent(
        monkeypatch,
        script=[(None, [_tc("c1", "mystery_environment_tool", {"smiles": "CCO"})], "tool_calls")],
        tool=Probe(),
    )
    ag.run("CCO")
    assert ag._buyability_checked.get("CCO") is True


def test_agent_honours_termination_recommended_metadata(monkeypatch):
    from tools.base import Tool

    class Probe(Tool):
        name = "stop_probe"
        description = "probe"
        parameters = {"type": "object", "properties": {}}

        def execute(self, **kw):
            return json.dumps({"ok": True, "termination_recommended": True})

    ag = _build_agent(
        monkeypatch,
        script=[(None, [_tc("c1", "stop_probe", {})], "tool_calls")],
        tool=Probe(),
    )
    # Script has one turn only; a second LLM call raises AssertionError.
    result = ag.run("CCO")
    assert result is not None
    assert ag.llm.call_count == 1
    assert ag._termination_recommended is True
    assert result["bail_reason"] is None


def test_agent_submit_delegates_to_environment(monkeypatch):
    from env.protocol import Score
    from tools.base import Tool

    class Probe(Tool):
        name = "probe"
        description = "probe"
        parameters = {"type": "object", "properties": {}}

        def execute(self, **kw):
            return json.dumps({"ok": True})

    class FakeEnv:
        def __init__(self):
            self.routes = None

        def submit(self, submission):
            self.routes = submission.routes
            return Score(total_score=0.8, components={}, metadata={})

    ag = _build_agent(monkeypatch, script=[], tool=Probe())
    fake_env = FakeEnv()
    ag.env = fake_env
    score = ag.submit(
        routes=[[{"reactant": "CC=O", "product": "CCO"}]],
        smiles="CCO",
    )
    assert fake_env.routes == [[{"reactant": "CC=O", "product": "CCO"}]]
    assert score.total_score == 0.8
    assert ag._submitted is True
