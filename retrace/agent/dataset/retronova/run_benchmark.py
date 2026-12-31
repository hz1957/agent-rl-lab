#!/usr/bin/env python
"""Run the ReTRACE agent on RetroNova benchmark questions (loose / own-tools mode).

Questions and scoring come from the RetroEnv benchmark (benchmarks v1.3
tier0b + tier1 + tier2 by default); the ReTRACE agent answers each single-step
question with its own tools and prompt, emits a ``FINAL ANSWER:`` JSON block,
and the driver converts that into the RetroNova ``ranked-precursors-v2``
submission format. Scoring is delegated to ``retroenv_bridge.py`` which runs
under the RetroEnv venv.

Never put API keys in YAML: keys are read from the environment, or injected
from ``retroenv/.env`` (``RETROENV_MODEL_API_KEY``) into ``LLM_API_KEY``.
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import yaml

AGENT_DIR = Path(__file__).resolve().parents[2]  # retrace/agent
REPO_ROOT = AGENT_DIR.parents[1]  # agent-rl-lab
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(AGENT_DIR))

RETROENV_DIR = REPO_ROOT / "retroenv"
RETROENV_FINE = RETROENV_DIR / "FineEnvs" / "09-retroenv"
RETROENV_PY = RETROENV_FINE / ".venv" / "bin" / "python"
BRIDGE = HERE / "retroenv_bridge.py"
DEPLOYMENT_YAML = AGENT_DIR / "deployment.local.yaml"
OVERLAY_YAML = HERE / "config.yaml"
MARKER = "FINAL ANSWER:"
MAX_CANDIDATES = 3


def deep_merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def read_env_value(env_path: Path, key: str) -> str | None:
    """Read one KEY=VALUE from a dotenv file without touching os.environ."""
    if not env_path.is_file():
        return None
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == key:
            return v.strip().strip('"').strip("'")
    return None


def configure_env() -> None:
    """Inject the Aliyun key (if needed) and bypass proxies for the endpoint."""
    for k in ("NO_PROXY", "no_proxy"):
        os.environ[k] = "*"
    if not os.environ.get("LLM_API_KEY"):
        key = read_env_value(RETROENV_DIR / ".env", "RETROENV_MODEL_API_KEY")
        if key:
            os.environ["LLM_API_KEY"] = key


def parse_final_answer(text: str) -> list[list[str]] | None:
    """Extract the JSON array-of-arrays after the last FINAL ANSWER: marker."""
    if not text or MARKER not in text:
        return None
    tail = text.rsplit(MARKER, 1)[1].strip()
    if tail.startswith("```"):
        tail = tail.split("\n", 1)[1] if "\n" in tail else ""
    start, end = tail.find("["), tail.rfind("]")
    if start < 0 or end < start:
        return None
    snippet = tail[start : end + 1]
    try:
        data = json.loads(snippet)
    except ValueError:
        try:
            data = ast.literal_eval(snippet)
        except (ValueError, SyntaxError):
            return None
    if not isinstance(data, list):
        return None
    sets: list[list[str]] = []
    for item in data:
        if isinstance(item, str):
            item = [item]
        if not isinstance(item, list) or not item:
            continue
        smiles = [str(s).strip() for s in item if isinstance(s, str) and s.strip()]
        if smiles:
            sets.append(smiles)
        if len(sets) >= MAX_CANDIDATES:
            break
    return sets


def build_submission(target: str, precursor_sets: list[list[str]]) -> dict:
    routes = []
    for smiles_list in precursor_sets:
        routes.append({
            "type": "mol",
            "smiles": target,
            "children": [{
                "type": "reaction",
                "children": [
                    {"type": "mol", "smiles": s, "in_stock": False, "children": []}
                    for s in smiles_list
                ],
            }],
        })
    return {"routes": routes}


def extract_prediction(messages: list[dict]) -> tuple[list[list[str]] | None, str | None]:
    for msg in reversed(messages or []):
        if msg.get("role") != "assistant":
            continue
        content = msg.get("content")
        if isinstance(content, str) and MARKER in content:
            return parse_final_answer(content), content
    return None, None


def run_one(job: dict) -> dict:
    """Child process entrypoint for a single question."""
    from core.config import load_config
    from core import build_agent

    configure_env()
    out_ep = Path(job["output"]) / "episodes" / job["episode"]
    out_ep.parent.mkdir(parents=True, exist_ok=True)
    log_path = Path(job["output"]) / "logs" / (out_ep.stem + ".log")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    import logging
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
    root.addHandler(fh)
    root.setLevel(logging.INFO)

    overlay = yaml.safe_load(OVERLAY_YAML.read_text(encoding="utf-8")) or {}
    config = load_config(config_path=str(DEPLOYMENT_YAML), thinking="fast", cli_overrides=overlay)

    t0 = time.time()
    episode = {
        "question": job["key"],
        "tier": job["tier"],
        "target": job["target"],
        "mode": "shared",
        "status": "ok",
        "errors": [],
        "submission": None,
        "n_routes": 0,
        "turns": 0,
        "tool_calls": 0,
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "latency_seconds": 0.0},
        "resolved_models": [config.get("llm_model")],
        "transcript": [],
        "retrace": {},
    }
    try:
        agent = build_agent(config)
        result = agent.run(job["target"])
        messages = result.get("messages", [])
        sets, final_text = extract_prediction(messages)
        if sets:
            episode["submission"] = build_submission(job["target"], sets)
            episode["n_routes"] = len(sets)
        episode["errors"] = [result.get("error")] if result.get("error") else []
        if result.get("bailed_out") or result.get("error"):
            # Unrecoverable LLM/tool failure before an answer was produced.
            if not sets:
                episode["status"] = "api_error"
        episode["turns"] = result.get("iterations") or 0
        episode["tool_calls"] = sum(
            1 for m in messages if m.get("role") == "assistant" and m.get("tool_calls")
        )
        usage = result.get("usage") or {}
        episode["usage"] = {
            "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
            "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
            "latency_seconds": round(time.time() - t0, 2),
        }
        episode["transcript"] = messages
        episode["retrace"] = {
            "final_text": final_text,
            "success": result.get("success"),
            "bail_reason": result.get("bail_reason"),
        }
    except Exception as exc:  # noqa: BLE001 - record and keep going
        episode["status"] = "api_error"
        episode["errors"].append(f"{type(exc).__name__}: {exc}")
        episode["retrace"] = {"traceback": traceback.format_exc()}
        episode["usage"]["latency_seconds"] = round(time.time() - t0, 2)

    with open(out_ep, "w", encoding="utf-8") as f:
        json.dump(episode, f, ensure_ascii=False, indent=2, default=str)
    return {
        "key": job["key"],
        "status": episode["status"],
        "n_routes": episode["n_routes"],
        "latency_s": episode["usage"]["latency_seconds"],
        "error": episode["errors"][0] if episode["errors"] else None,
    }


def fetch_questions(tiers: list[str], tmp_dir: Path) -> dict:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out = tmp_dir / "questions.json"
    cmd = [
        str(RETROENV_PY), str(BRIDGE), "questions",
        "--tiers", *tiers, "--out", str(out),
    ]
    subprocess.run(cmd, check=True)
    return json.loads(out.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=None, help="Run directory (default: runs/<timestamp>)")
    ap.add_argument("--tiers", nargs="+", default=["tier0b", "tier1", "tier2"])
    ap.add_argument("--limit", type=int, default=None, help="Run only the first N questions")
    ap.add_argument("--keys", nargs="*", default=None, help="Restrict to these question keys")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--model", default="qwen3.8-max-0902")
    args = ap.parse_args()

    configure_env()
    output = Path(args.output) if args.output else HERE / "runs" / time.strftime("%Y%m%d-%H%M%S")
    output.mkdir(parents=True, exist_ok=True)

    payload = fetch_questions(args.tiers, output / "cache")
    questions = payload["questions"]
    if args.keys:
        keys = set(args.keys)
        questions = [q for q in questions if q["key"] in keys]
    if args.limit is not None:
        questions = questions[: args.limit]

    identity = {
        "model": args.model,
        "steps": "all",
        "prediction_format": "ranked-precursors-v2",
        "max_candidates": MAX_CANDIDATES,
        "tiers": args.tiers,
        "benchmarks": payload.get("benchmarks"),
        "modes": ["all", "substrate"],
        "driver": "retrace/dataset/retronova/run_benchmark.py",
    }
    (output / "identity.json").write_text(json.dumps(identity, indent=2), encoding="utf-8")

    jobs = [
        {
            "key": q["key"],
            "tier": q["tier"],
            "target": q["target"],
            "episode": q["episode"],
            "output": str(output),
        }
        for q in questions
    ]
    if args.skip_existing:
        jobs = [j for j in jobs if not (output / "episodes" / j["episode"]).is_file()]
    print(f"Running {len(jobs)} questions -> {output}")

    ctx = mp.get_context("spawn")
    pending = list(jobs)
    running: list[tuple[mp.Process, dict]] = []
    while pending or running:
        while pending and len(running) < max(1, args.workers):
            job = pending.pop(0)
            proc = ctx.Process(target=run_one, args=(job,))
            proc.start()
            running.append((proc, job))
        time.sleep(1.0)
        for entry in list(running):
            proc, job = entry
            if proc.is_alive():
                continue
            proc.join()
            running.remove(entry)
            print(f"done {job['key']} exit={proc.exitcode}", flush=True)

    subprocess.run(
        [
            str(RETROENV_PY), str(BRIDGE), "score",
            "--output", str(output), "--model", args.model,
            "--tiers", *args.tiers,
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
