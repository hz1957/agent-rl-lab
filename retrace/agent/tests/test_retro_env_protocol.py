"""Step 2: RetroEnv protocol and in-process adapter."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest


class _Tool:
    def __init__(self, name, result, scope="env"):
        self.name = name
        self.description = f"fake {name}"
        self.parameters = {"type": "object", "properties": {}}
        self.tier = 1
        self.scope = scope
        self.calls = []
        self.result = result

    def execute(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.result, Exception):
            raise self.result
        if callable(self.result):
            return self.result(**kwargs)
        return self.result


def _env_with(*tools):
    from tools.base import ToolRegistry

    registry = ToolRegistry(scope="env")
    for tool in tools:
        registry.register(tool)
    return SimpleNamespace(tools=registry)


def test_in_process_env_satisfies_protocol_and_resets():
    from env import InProcessRetroEnv, Observation, RetroEnv, RetroTask

    env = InProcessRetroEnv(_env_with())
    assert isinstance(env, RetroEnv)

    task = RetroTask(smiles="CCO", task_id="case-1", metadata={"benchmark": "unit"})
    obs = env.reset(task)
    assert isinstance(obs, Observation)
    assert obs.task == task
    assert "CCO" in obs.message
    assert env.current_task == task
    env.close()


def test_tools_returns_schemas_without_internal_tools():
    from env import InProcessRetroEnv, ToolSchema

    env = InProcessRetroEnv(_env_with(
        _Tool("validate_smiles", json.dumps({"ok": True})),
        _Tool("_internal", json.dumps({"ok": True})),
    ))
    schemas = env.tools()
    assert schemas == [
        ToolSchema(
            name="validate_smiles",
            description="fake validate_smiles",
            parameters={"type": "object", "properties": {}},
        )
    ]
    env.close()


def test_call_returns_structured_tool_result_and_metadata():
    from env import InProcessRetroEnv, ToolResult

    payload = {
        "buyable": True,
        "route_count": 2,
        "budget_remaining": 17,
        "violations": ["one violation"],
        "termination_recommended": True,
        "result_id": "r-1",
    }
    tool = _Tool("check_buyability", json.dumps(payload))
    env = InProcessRetroEnv(_env_with(tool))

    result = env.call("check_buyability", {"smiles": "CCO"})
    assert isinstance(result, ToolResult)
    assert result.status == "ok"
    assert json.loads(result.content) == payload
    assert result.metadata["buyable"] is True
    assert result.metadata["route_count"] == 2
    assert result.metadata["budget_remaining"] == 17
    assert result.metadata["violations"] == ["one violation"]
    assert result.metadata["result_id"] == "r-1"
    assert result.termination_recommended is True
    assert tool.calls == [{"smiles": "CCO"}]
    env.close()


def test_call_reports_unknown_and_execution_errors():
    from env import InProcessRetroEnv

    env = InProcessRetroEnv(_env_with(
        _Tool("explodes", RuntimeError("boom")),
        _Tool("bad_request", json.dumps({"error": "missing smiles"})),
    ))

    unknown = env.call("nope", {})
    assert unknown.status == "error"
    assert "nope" in unknown.metadata["error"]

    raised = env.call("explodes", {})
    assert raised.status == "error"
    assert "boom" in raised.metadata["error"]

    invalid = env.call("bad_request", {})
    assert invalid.status == "error"
    assert invalid.metadata["error"] == "missing smiles"
    env.close()


def test_submit_scores_routes_and_returns_best_score():
    from env import InProcessRetroEnv, RouteSubmission, Score

    scores = iter([0.4, 0.9])

    def score_route(smiles, route_steps):
        steps = json.loads(route_steps)
        return json.dumps({
            "total_score": next(scores),
            "feasibility_score": 0.8,
            "bottleneck": steps[0]["product"],
        })

    scorer = _Tool("score_route", score_route)
    env = InProcessRetroEnv(_env_with(scorer))
    route_a = [{"reactants": ["CCO"], "product": "CC=O"}]
    route_b = [{"reactants": ["CCO"], "product": "CC(=O)O"}]
    submission = RouteSubmission(smiles="CCO", routes=[route_a, route_b])

    score = env.submit(submission)
    assert isinstance(score, Score)
    assert score.total_score == 0.9
    assert score.metadata["route_index"] == 1
    assert len(scorer.calls) == 2
    assert scorer.calls[0] == {
        "smiles": "CCO",
        "route_steps": json.dumps(route_a),
    }
    env.close()


def test_submit_requires_scorer_and_routes():
    from env import InProcessRetroEnv, RouteSubmission

    env = InProcessRetroEnv(_env_with())
    with pytest.raises(RuntimeError, match="score_route"):
        env.submit(RouteSubmission(smiles="CCO", routes=[[{"product": "CC=O"}]]))

    env = InProcessRetroEnv(_env_with(_Tool("score_route", json.dumps({}))))
    with pytest.raises(ValueError, match="at least one route"):
        env.submit(RouteSubmission(smiles="CCO", routes=[]))
    env.close()


def test_closed_env_rejects_calls():
    from env import InProcessRetroEnv, RouteSubmission, RetroTask

    env = InProcessRetroEnv(_env_with(_Tool("score_route", json.dumps({}))))
    env.close()
    assert env.closed is True
    with pytest.raises(RuntimeError, match="closed"):
        env.reset(RetroTask(smiles="CCO"))
    with pytest.raises(RuntimeError, match="closed"):
        env.call("score_route", {})
    with pytest.raises(RuntimeError, match="closed"):
        env.submit(RouteSubmission(smiles="CCO", routes=[[{"product": "CC=O"}]]))
