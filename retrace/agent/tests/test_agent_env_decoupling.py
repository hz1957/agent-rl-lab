"""Step 1 of agent/environment decoupling.

Covers:
- environment tools vs agent-local memory tools are split by ownership;
- the visible registry on the legacy ``build_agent(config)`` entrypoint
  stays a composite so existing tests can still ``register()`` overrides;
- config models are split into ``EnvConfig`` / ``AgentConfig`` with a
  flat ``RetraceConfig`` root used by schema validation.
"""
from __future__ import annotations

import json

import pytest


AGENT_LOCAL_TOOLS = {
    "todo_write",
    "todo_read",
    "save_best_route",
    "list_best_routes",
    "get_best_route",
    "backtrack_and_summarize",
    "load_result",
    "read_doc",
}

ENV_TOOLS = {
    "validate_smiles",
    "analyze_molecule",
    "compare_molecules",
    "identify_bonds",
    "retro_decompose",
    "apply_template",
    "suggest_templates",
    "rank_routes",
}


def _offline_config(tmpdir: str) -> dict:
    return {
        "llm": {
            "base_url": "http://localhost:0",
            "model": "fake",
            "temperature": 0.0,
            "max_tokens": 1024,
        },
        "agent": {
            "max_depth": 12,
            "max_iterations": 50,
            "iteration_billable_tools": ["suggest_templates", "neural_retro"],
            "stop_after_distinct_routes": 3,
            "tool_timeout_s": 5,
            "wallclock_s": 60,
            "auto_finish_after_saved": None,
        },
        "scratchpad": {"max_routes": 10},
        "prompts": {
            "core": "prompts/core.md",
            "sections_dir": "prompts/sections",
            "messages_dir": "prompts/messages",
        },
        "result_store": {
            "dir": tmpdir + "/_session_{session}",
            "summary_max_chars": 800,
            "keep_recent_full_per_tool": 4,
            "retention_days": 0,
        },
        "postprocess": {"enabled": False},
        "neural_retro": {"enabled": False},
        "verifier": {"enabled": False},
        "templates": {"dataset_dir": None},
        "stocks": {},
        "precedent_recall": {"enabled": False},
    }


class _FakeTool:
    def __init__(self, name: str, scope: str = "agent"):
        self.name = name
        self.description = "fake"
        self.parameters = {"type": "object", "properties": {}}
        self.tier = 1
        self.scope = scope

    def execute(self, **kwargs) -> str:
        return json.dumps({"fake": self.name})


# ---- config split ---------------------------------------------------


def test_config_models_split_env_and_agent_ownership():
    from services.config_models import AgentConfig, EnvConfig, RetraceConfig

    env_fields = set(EnvConfig.model_fields)
    agent_fields = set(AgentConfig.model_fields)
    assert env_fields.isdisjoint(agent_fields)
    assert env_fields | agent_fields == set(RetraceConfig.model_fields)

    assert {"templates", "suggest_templates", "stocks", "neural_retro",
            "verifier", "precedent_recall"} <= env_fields
    assert {"llm", "agent", "scratchpad", "prompts", "postprocess",
            "result_store", "compaction", "evaluation"} <= agent_fields

    # Strict ownership: agent-only keys are rejected by EnvConfig and
    # env-only keys are rejected by AgentConfig.
    with pytest.raises(Exception):
        EnvConfig.model_validate({"llm": {"model": "fake"}})
    with pytest.raises(Exception):
        AgentConfig.model_validate({"verifier": {"enabled": False}})

    # Flat root still validates the full runtime config.
    from core.config import BASE_CONFIG
    from services.config_schema import validate_config

    RetraceConfig.model_validate(BASE_CONFIG)
    assert validate_config(BASE_CONFIG, strict=True) == 0


# ---- tool registry ownership ---------------------------------------


def test_registry_tracks_scope_and_falls_back():
    from tools.base import ToolRegistry

    env_reg = ToolRegistry(scope="env")
    env_reg.register(_FakeTool("validate_smiles", scope="env"))
    assert env_reg.tool_names == ["validate_smiles"]
    assert env_reg.get("validate_smiles").scope == "env"
    with pytest.raises(ValueError):
        env_reg.register(_FakeTool("todo_write"))  # agent scope in env registry

    memory_reg = ToolRegistry(scope="agent")
    memory_reg.register(_FakeTool("todo_write"))

    visible = ToolRegistry(fallback=[env_reg, memory_reg])
    assert set(visible.tool_names) == {"validate_smiles", "todo_write"}
    assert visible.get("validate_smiles") is env_reg.get("validate_smiles")
    assert visible.get("todo_write") is memory_reg.get("todo_write")

    # Local registration overrides fallback lookups.
    override = _FakeTool("validate_smiles")
    visible.register(override)
    assert visible.get("validate_smiles") is override
    assert visible.execute("validate_smiles", {}) == json.dumps({"fake": "validate_smiles"})
    # Fallback tools still execute.
    assert visible.execute("todo_write", {}) == json.dumps({"fake": "todo_write"})


# ---- factory split --------------------------------------------------


def test_build_env_contains_only_env_tools(tmpdir):
    from core.agent_factory import build_env

    env = build_env(_offline_config(str(tmpdir)))
    names = set(env.tools.tool_names)
    assert ENV_TOOLS <= names
    assert names.isdisjoint(AGENT_LOCAL_TOOLS)
    assert all(t.scope == "env" for t in env.tools._tools.values())


def test_build_agent_composes_env_and_memory_tools(tmpdir):
    from core.agent_factory import build_agent, build_env

    config = _offline_config(str(tmpdir))
    env = build_env(config)
    agent = build_agent(config, env=env)

    visible = set(agent.tools.tool_names)
    assert ENV_TOOLS <= visible
    assert AGENT_LOCAL_TOOLS <= visible
    assert set(agent.env.registry.tool_names).isdisjoint(AGENT_LOCAL_TOOLS)
    assert set(agent.memory_tools.tool_names) == AGENT_LOCAL_TOOLS
    assert all(t.scope == "agent" for t in agent.memory_tools._tools.values())

    # Legacy override seam still works on the visible composite registry.
    agent.tools.register(_FakeTool("suggest_templates"))
    assert agent.tools.get("suggest_templates").scope == "agent"
    assert agent.tools.execute("suggest_templates", {}) == json.dumps(
        {"fake": "suggest_templates"}
    )


def test_legacy_build_agent_creates_env_automatically(tmpdir):
    from core.agent_factory import build_agent

    agent = build_agent(_offline_config(str(tmpdir)))
    assert set(agent.env.registry.tool_names).isdisjoint(AGENT_LOCAL_TOOLS)
    assert AGENT_LOCAL_TOOLS <= set(agent.memory_tools.tool_names)
    assert ENV_TOOLS <= set(agent.tools.tool_names)


# ---- evaluation driver protocol path ---------------------------------


def test_evaluation_scores_route_via_env_submit():
    from core.evaluation import _score_route_via_env
    from env.protocol import RouteSubmission, Score

    class FakeEnv:
        def __init__(self):
            self.submission = None

        def submit(self, submission: RouteSubmission) -> Score:
            self.submission = submission
            return Score(
                total_score=0.75,
                components={"feasibility_score": 0.8},
                metadata={"route_index": 0},
            )

    env = FakeEnv()
    steps = [{"product": "CCO", "reactants": ["CC=O"]}]
    out = _score_route_via_env(env, "CCO", steps)
    assert env.submission.smiles == "CCO"
    assert env.submission.routes == [steps]
    assert out["total_score"] == 0.75
    assert out["feasibility_score"] == 0.8
    assert out["_metadata"] == {"route_index": 0}


def test_build_agent_exposes_retro_env_protocol(tmpdir):
    from core.agent_factory import build_agent
    from core.evaluation import _score_route_via_env
    from env.in_process import InProcessRetroEnv

    class _FakeScoreTool(_FakeTool):
        def __init__(self):
            super().__init__("score_route", scope="env")

        def execute(self, **kwargs) -> str:
            return json.dumps({"total_score": 0.42, "feasibility_score": 0.5})

    agent = build_agent(_offline_config(str(tmpdir)))
    assert isinstance(agent.env, InProcessRetroEnv)
    agent.env.registry.register(_FakeScoreTool())

    steps = [{"product": "CCO", "reactants": ["CC=O"]}]
    score = agent.submit([steps], smiles="CCO")
    assert score.total_score == 0.42
    assert agent._submitted is True

    out = _score_route_via_env(agent.env, "CCO", steps)
    assert out["total_score"] == 0.42
    assert out["feasibility_score"] == 0.5
