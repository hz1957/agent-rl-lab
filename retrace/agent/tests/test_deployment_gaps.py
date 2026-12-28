"""Regression tests for deployment gaps: stock-cost unification, dotenv, online checks."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

HARNESS = Path(__file__).resolve().parents[1]


def _write_config(tmp_path, **overrides):
    cfg = {
        "llm": {"base_url": "https://main.invalid", "model": "fixture"},
        "postprocess": {"enabled": False},
        "verifier": {"enabled": False},
        "stocks": {},
        "result_store": {"dir": str(tmp_path / "runs"), "retention_days": 0},
        "neural_retro": {"enabled": False},
        "precedent_recall": {"enabled": False},
        "templates": {"dataset_dir": None},
    }
    cfg.update(overrides)
    path = tmp_path / "deploy.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


# ── Item 1: stocks feed cost scoring ─────────────────────────────────────


def test_buyability_chain_accepts_multiple_legacy_csv_files(tmp_path):
    from tools.verifier.buyability import BuyabilityChain

    a = tmp_path / "a.csv"
    a.write_text("smiles\nCCO\n")
    b = tmp_path / "b.csv"
    b.write_text("canonical_smiles\nCCN\n")

    chain = BuyabilityChain(legacy_csv_files=[str(a), str(b)], use_molbloom=False)
    assert chain.lookup("CCO")["source"] == "legacy_csv"
    assert chain.lookup("CCN")["source"] == "legacy_csv"
    assert chain.lookup("CCC")["source"] == "none"


def test_legacy_csv_cache_is_keyed_by_path(tmp_path):
    from tools.verifier.buyability import BuyabilityChain

    a = tmp_path / "a.csv"
    a.write_text("smiles\nCCO\n")
    b = tmp_path / "b.csv"
    b.write_text("smiles\nCCN\n")

    first = BuyabilityChain(legacy_csv_files=[str(a)], use_molbloom=False)
    second = BuyabilityChain(legacy_csv_files=[str(b)], use_molbloom=False)
    assert first.lookup("CCO")["source"] == "legacy_csv"
    assert second.lookup("CCO")["source"] == "none"
    assert second.lookup("CCN")["source"] == "legacy_csv"
    assert first.lookup("CCN")["source"] == "none"


def test_legacy_csv_dir_still_works(tmp_path):
    from tools.verifier.buyability import BuyabilityChain

    d = tmp_path / "stocks"
    d.mkdir()
    (d / "one.csv").write_text("smiles\nCCO\n")
    chain = BuyabilityChain(legacy_csv_dir=str(d), use_molbloom=False)
    assert chain.lookup("CCO")["source"] == "legacy_csv"


def test_factory_wires_stocks_into_verifier_cost_scoring(tmp_path):
    from core import build_agent
    from core.config import load_config

    stock = tmp_path / "catalog.csv"
    stock.write_text("smiles\nCCO\n")
    path = _write_config(
        tmp_path,
        stocks={"BioNav-stock": str(stock)},
        verifier={
            "enabled": True,
            "feasibility": {
                "judge": {"enabled": False},
                "rater": {"http_url": "https://rater.invalid"},
            },
            "cost": {
                "enamine_index": None,
                "buyability_db": None,
                "legacy_csvs": None,
                "chemprice": {"enabled": False},
            },
            "greenness": {"condition_http_url": None},
        },
    )
    with patch("core.agent_factory.LLMClient"), \
            patch("tools.check_buyability.CheckBuyabilityTool._load_stock_cached", return_value=()):
        agent = build_agent(load_config(path))
    verifier = agent.tools.get("score_route")
    assert verifier is not None
    verifier.buyability.use_molbloom = False
    assert verifier.buyability.lookup("CCO")["source"] == "legacy_csv"


def test_explicit_legacy_csvs_wins_over_stocks(tmp_path):
    from core import build_agent
    from core.config import load_config

    stock = tmp_path / "catalog.csv"
    stock.write_text("smiles\nCCO\n")
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    (legacy_dir / "l.csv").write_text("smiles\nCCN\n")
    path = _write_config(
        tmp_path,
        stocks={"BioNav-stock": str(stock)},
        verifier={
            "enabled": True,
            "feasibility": {
                "judge": {"enabled": False},
                "rater": {"http_url": "https://rater.invalid"},
            },
            "cost": {
                "enamine_index": None,
                "buyability_db": None,
                "legacy_csvs": str(legacy_dir),
                "chemprice": {"enabled": False},
            },
            "greenness": {"condition_http_url": None},
        },
    )
    with patch("core.agent_factory.LLMClient"), \
            patch("tools.check_buyability.CheckBuyabilityTool._load_stock_cached", return_value=()):
        agent = build_agent(load_config(path))
    chain = agent.tools.get("score_route").buyability
    chain.use_molbloom = False
    assert chain.lookup("CCN")["source"] == "legacy_csv"
    assert chain.lookup("CCO")["source"] == "none"


def test_standalone_explore_branches_chain_uses_stocks(tmp_path):
    from core import build_agent
    from core.config import load_config

    stock = tmp_path / "catalog.csv"
    stock.write_text("smiles\nCCO\n")
    path = _write_config(
        tmp_path,
        stocks={"BioNav-stock": str(stock)},
        verifier={"enabled": False},
    )
    with patch("core.agent_factory.LLMClient"), \
            patch("tools.check_buyability.CheckBuyabilityTool._load_stock_cached", return_value=()):
        agent = build_agent(load_config(path))
    chain = agent.tools.get("explore_branches")._buyability
    chain.use_molbloom = False
    assert chain.lookup("CCO")["source"] == "legacy_csv"


# ── Item 2: cwd-independent .env loading ─────────────────────────────────


def test_dotenv_loads_agent_root_env_regardless_of_cwd(tmp_path, monkeypatch):
    from core import llm_client

    agent_root = tmp_path / "agent"
    core_dir = agent_root / "core"
    core_dir.mkdir(parents=True)
    (agent_root / ".env").write_text("LLM_API_KEY=from-agent-root\n")
    workdir = tmp_path / "elsewhere"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("_AGENT_DOTENV_LOADED", raising=False)

    with patch.dict(os.environ, {}, clear=False):
        llm_client._load_dotenv_once(here=str(core_dir))
        assert os.environ.get("LLM_API_KEY") == "from-agent-root"


def test_dotenv_exported_env_wins(tmp_path, monkeypatch):
    from core import llm_client

    agent_root = tmp_path / "agent"
    core_dir = agent_root / "core"
    core_dir.mkdir(parents=True)
    (agent_root / ".env").write_text("LLM_API_KEY=from-agent-root\n")
    monkeypatch.delenv("_AGENT_DOTENV_LOADED", raising=False)
    monkeypatch.setenv("LLM_API_KEY", "exported")

    llm_client._load_dotenv_once(here=str(core_dir))

    assert os.environ["LLM_API_KEY"] == "exported"
    monkeypatch.delenv("_AGENT_DOTENV_LOADED", raising=False)


def test_dotenv_cwd_fallback_still_works(tmp_path, monkeypatch):
    from core import llm_client

    agent_root = tmp_path / "agent"
    core_dir = agent_root / "core"
    core_dir.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("RETROPLANNER_HTTP_URL=https://from-cwd.invalid\n")
    monkeypatch.delenv("RETROPLANNER_HTTP_URL", raising=False)
    monkeypatch.delenv("_AGENT_DOTENV_LOADED", raising=False)

    with patch.dict(os.environ, {}, clear=False):
        llm_client._load_dotenv_once(here=str(core_dir))
        assert os.environ.get("RETROPLANNER_HTTP_URL") == "https://from-cwd.invalid"


def test_env_example_lists_new_variables():
    text = (HARNESS / ".env.example").read_text()
    for key in (
        "RXNGraphormer_URL",
        "CONDITION_PREDICTOR_URL",
        "LLM_FALLBACK_API_KEY",
        "OPENAI_API_KEY",
        "SANITY_JUDGE_BASE_URL",
        "AGENT_CONFIG",
        "RETRO_AGENT_DISABLE_TARGET_PREFETCH",
        "RETRACE_ROOT",
    ):
        assert key in text, key


# ── Item 3: check-config --online ────────────────────────────────────────


def test_check_config_offline_does_not_probe(tmp_path, monkeypatch):
    from core import online_check
    import main

    path = _write_config(tmp_path)
    with patch.object(online_check, "_probe_health") as probe:
        rc = main.main(["check-config", "--config", str(path)])
    assert rc == 0
    probe.assert_not_called()


def test_online_check_passes_and_hides_secrets(tmp_path, monkeypatch):
    from core.online_check import CheckResult, run_online_checks
    from core.config import load_config

    stock = tmp_path / "stock.csv"
    stock.write_text("smiles\nCCO\n")
    path = _write_config(
        tmp_path,
        stocks={"BioNav-stock": str(stock), "Zinc_Fix-stock": str(stock)},
        neural_retro={
            "enabled": True,
            "engines": ["rxngraphormer"],
            "rxngraphormer_url": "https://rxng.invalid/single_step",
        },
        verifier={
            "enabled": True,
            "feasibility": {
                "judge": {"enabled": False},
                "rater": {"http_url": "https://rater.invalid/reaction_rater"},
            },
            "cost": {
                "enamine_index": None,
                "buyability_db": None,
                "legacy_csvs": None,
                "chemprice": {"enabled": False},
            },
            "greenness": {"condition_http_url": "https://cond.invalid/condition"},
        },
    )
    monkeypatch.setenv("LLM_API_KEY", "super-secret-key-value")
    cfg = load_config(path)
    with patch("core.online_check._probe_health",
               return_value=(200, '{"ready": true}', None)):
        results = run_online_checks(cfg, timeout=1.0)
    assert all(isinstance(r, CheckResult) for r in results)
    assert not [r for r in results if r.status == "fail"], results
    rendered = "\n".join(f"{r.status} {r.name} {r.detail}" for r in results)
    assert "super-secret-key-value" not in rendered
    assert any("rxngraphormer" in r.name for r in results)
    assert any("rater" in r.name for r in results)
    assert any("condition" in r.name for r in results)


def test_online_check_fails_on_unreachable_endpoint_and_missing_asset(tmp_path, monkeypatch):
    from core.online_check import run_online_checks
    from core.config import load_config

    path = _write_config(
        tmp_path,
        stocks={"BioNav-stock": str(tmp_path / "missing.csv")},
        neural_retro={
            "enabled": True,
            "engines": ["rxngraphormer"],
            "rxngraphormer_url": "https://rxng.invalid/single_step",
        },
    )
    monkeypatch.setenv("LLM_API_KEY", "fixture")
    cfg = load_config(path)
    with patch("core.online_check._probe_health", return_value=(None, "", "ConnectionRefused")):
        results = run_online_checks(cfg, timeout=1.0)
    fails = [r for r in results if r.status == "fail"]
    assert any("rxngraphormer" in r.name for r in fails)
    assert any("stock" in r.name for r in fails)


def test_check_config_online_cli_exit_codes(tmp_path):
    stock = tmp_path / "stock.csv"
    stock.write_text("smiles\nCCO\n")
    path = _write_config(
        tmp_path,
        stocks={"BioNav-stock": str(stock), "Zinc_Fix-stock": str(stock)},
    )
    env = {**os.environ, "LLM_API_KEY": "fixture-secret", "PYTHONPATH": str(HARNESS)}
    script = (
        "import sys, main; "
        "from unittest.mock import patch; "
        "sys.exit(main.main(['check-config', '--online', '--config', sys.argv[1]]))"
    )
    with patch.dict(os.environ, {"LLM_API_KEY": "fixture-secret"}):
        # Stub health probe inside the child process via a small wrapper.
        wrapper = tmp_path / "wrapper.py"
        wrapper.write_text(
            "import sys\n"
            f"sys.path.insert(0, {str(HARNESS)!r})\n"
            "from unittest.mock import patch\n"
            "import main\n"
            "with patch('core.online_check._probe_health', return_value=(200, '{}', None)):\n"
            "    rc = main.main(['check-config', '--online', '--config', sys.argv[1]])\n"
            "sys.exit(rc)\n"
        )
        ok = subprocess.run([sys.executable, str(wrapper), str(path)], cwd=HARNESS,
                            capture_output=True, text=True, env=env)
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "fixture-secret" not in ok.stdout + ok.stderr

    bad = _write_config(tmp_path, stocks={"BioNav-stock": str(tmp_path / "missing.csv")})
    with patch.dict(os.environ, {"LLM_API_KEY": "fixture-secret"}):
        fail = subprocess.run([sys.executable, str(wrapper), str(bad)], cwd=HARNESS,
                              capture_output=True, text=True, env=env)
    assert fail.returncode == 1
    assert "FAIL" in fail.stdout
