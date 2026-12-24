"""External HTTP condition predictor integration tests.

The public ChemEnzyRetroPlanner condition_predictor endpoint returns ranked
condition lists (Catalyst/Reagent/Solvent/Temperature/Score arrays), while
score_route's greenness pillar consumes a single normalized top-condition
dict. These tests pin the adapter contract and configuration plumbing.
"""
from __future__ import annotations

import pytest
import yaml

from tools.verifier.condition_prediction import ConditionPredictorHTTPClient


class _Resp:
    def __init__(self, body, status_code=200):
        self._body = body
        self.status_code = status_code

    def json(self):
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


class _Session:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        item = self._responses[min(len(self.calls) - 1, len(self._responses) - 1)]
        if isinstance(item, Exception):
            raise item
        return item


BODY = {
    "status": "success",
    "results": {
        "conditions": {
            "Temperature": [80.0, 24.5, 120.0],
            "Solvent": ["DCM", "THF", "water"],
            "Reagent": ["K2CO3", "NaH", "acid"],
            "Catalyst": ["", "Pd/C", ""],
            "Score": ["0.20", "0.91", "0.40"],
        }
    },
}


def test_http_client_posts_reaction_and_selects_highest_score():
    client = ConditionPredictorHTTPClient(
        "https://condition.invalid/api/condition_predictor",
        timeout_s=12.0,
        retries=0,
        backoff_base=0.0,
    )
    session = _Session([_Resp(BODY)])
    client._session = session

    out = client.predict_top1("CC=O>>CCO")

    assert out == {
        "temperature": 24.5,
        "solvent": "THF",
        "reagent": "NaH",
        "catalyst": "Pd/C",
        "score": pytest.approx(0.91),
    }
    url, kwargs = session.calls[0]
    assert url == "https://condition.invalid/api/condition_predictor"
    assert kwargs["json"] == {"reaction": "CC=O>>CCO"}
    assert kwargs["timeout"] == 12.0


def test_http_client_rejects_unusable_payload_as_unavailable():
    client = ConditionPredictorHTTPClient("https://condition.invalid", retries=0)
    client._session = _Session([_Resp({"status": "error", "results": {}})])
    assert client.predict_top1("CC=O>>CCO") is None


def test_http_client_retries_5xx_then_succeeds():
    client = ConditionPredictorHTTPClient(
        "https://condition.invalid", retries=1, backoff_base=0.0
    )
    session = _Session([_Resp({}, status_code=503), _Resp(BODY)])
    client._session = session

    assert client.predict_top1("CC=O>>CCO")["solvent"] == "THF"
    assert len(session.calls) == 2


def test_score_route_uses_http_condition_client(monkeypatch):
    from tools.verifier.score_route import RouteVerifierTool

    tool = RouteVerifierTool(
        rater_http_url="https://rater.invalid",
        condition_http_url="https://condition.invalid",
        chemprice_enabled=False,
    )
    assert isinstance(tool.condition, ConditionPredictorHTTPClient)
    monkeypatch.setattr(
        tool.condition,
        "predict_top1",
        lambda rxn: {
            "temperature": 25.0,
            "solvent": "water",
            "reagent": "",
            "catalyst": "",
            "score": 0.9,
        },
    )
    notes = []
    green = tool._score_greenness(
        [{"reactants": ["CC=O"], "product": "CCO"}], notes
    )
    assert green["per_step"][0]["temperature_C"] == 25.0
    assert green["per_step"][0]["solvent"]["name"] == "water"
    assert green["score"] > 0


def test_score_route_degrades_step_when_http_condition_fails(monkeypatch):
    from tools.verifier.score_route import RouteVerifierTool

    tool = RouteVerifierTool(
        rater_http_url="https://rater.invalid",
        condition_http_url="https://condition.invalid",
        chemprice_enabled=False,
    )
    monkeypatch.setattr(tool.condition, "predict_top1", lambda rxn: None)
    notes = []
    green = tool._score_greenness(
        [{"reactants": ["CC=O"], "product": "CCO"}], notes
    )
    assert green["score"] == 0
    assert "condition prediction unavailable" in green["per_step"][0]["error"]
    assert any("condition prediction unavailable" in n for n in notes)


def test_deployment_validates_condition_http_url(monkeypatch):
    from core.config import load_config
    from core.deployment import validate_deployment

    monkeypatch.delenv("CONDITION_PREDICTOR_URL", raising=False)
    cfg = load_config(cli_overrides={
        "llm": {"base_url": "https://main.invalid", "model": "fixture"},
        "neural_retro": {"enabled": False},
        "verifier": {
            "enabled": True,
            "feasibility": {"rater": {"http_url": "https://rater.invalid"}},
            "greenness": {"condition_http_url": "ftp://bad.invalid"},
        },
    })
    with pytest.raises(ValueError, match="verifier.greenness.condition_http_url"):
        validate_deployment(cfg)

    cfg = load_config(cli_overrides={
        "llm": {"base_url": "https://main.invalid", "model": "fixture"},
        "neural_retro": {"enabled": False},
        "verifier": {
            "enabled": True,
            "feasibility": {"rater": {"http_url": "https://rater.invalid"}},
            "greenness": {
                "condition_http_url": "https://condition.invalid/api/condition_predictor"
            },
        },
    })
    validate_deployment(cfg)


def test_deployment_accepts_condition_env_override(monkeypatch):
    from core.config import load_config
    from core.deployment import validate_deployment

    monkeypatch.setenv("CONDITION_PREDICTOR_URL", "https://env-condition.invalid")
    cfg = load_config(cli_overrides={
        "llm": {"base_url": "https://main.invalid", "model": "fixture"},
        "neural_retro": {"enabled": False},
        "verifier": {"enabled": True,
                     "feasibility": {"rater": {"http_url": "https://rater.invalid"}}},
    })
    validate_deployment(cfg)


def test_local_deployment_yaml_points_at_public_condition_service():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    cfg = yaml.safe_load((root / "agent" / "deployment.local.yaml").read_text())
    green = cfg["verifier"]["greenness"]
    assert green["condition_http_url"].endswith("/retroplanner/api/condition_predictor")
    assert green["condition_model_dir"] is None
