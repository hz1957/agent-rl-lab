"""Run or score ranked one-step predictions on the RetroNova benchmark tiers."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv
from retroenv.benchmark import load_benchmark
from retroenv.chemistry import stable_hash
from retroenv_openenv import agent
from retroenv.retrieval import CORPORA

from . import benchmark_adapter as adapter
from .benchmark_chem import REAGENT_SOURCES
from .run_eval import PROVIDERS, write_json

ROOT = Path(__file__).resolve().parents[1]
RETROENV = ROOT.parents[1]
DEFAULT_BENCHMARKS = tuple(
    RETROENV / "benchmarks v1.3" / filename
    for filename in ("tier0a_anchor.json", "tier0b_reactions.json", "tier1_reactions.json", "tier2_gold.json")
)
CHAT_PROVIDERS = tuple(sorted(name for name, spec in PROVIDERS.items() if spec["backend"] == "openai"))
PREDICTION_FORMAT = "ranked-precursors-v2"


def source_manifest(paths: list[Path]) -> list[dict[str, str]]:
    return [
        {"path": os.path.relpath(path.resolve(), ROOT), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for path in paths
    ]


def recorded_source_paths(records: list[dict[str, str]]) -> list[Path]:
    paths = []
    for record in records:
        path = (ROOT / record["path"]).resolve()
        candidates = [path]
        if not path.exists() and path.parent == RETROENV / "benchmarks":
            candidates = [RETROENV / version / path.name for version in ("benchmarks v1.3", "benchmarks v1.2")]
        for candidate in candidates:
            if candidate.is_file() and hashlib.sha256(candidate.read_bytes()).hexdigest() == record["sha256"]:
                paths.append(candidate)
                break
        else:
            raise ValueError(f"Recorded benchmark source is missing or has changed: {record['path']}")
    return paths


def describe(questions: list[adapter.Question], notes: list[dict]) -> dict:
    tiers = {}
    for question in questions:
        row = tiers.setdefault(question.tier, {
            "questions": 0, "alternatives": 0, "substrate_labelled": 0,
            "substrate_inferred": 0, "substrate_full_fallback": 0,
        })
        row["questions"] += 1
        row["alternatives"] += len(question.answers) - 1
        row[f"substrate_{question.substrate_source}"] += 1
    return {"questions": len(questions), "tiers": tiers, "data_notes": notes}


def episode_path(output: Path, question: adapter.Question) -> Path:
    return output / "episodes" / f"{question.tier}-{stable_hash(question.key)}.json"


def read_episode(output: Path, question: adapter.Question, *, legacy: bool = False) -> dict | None:
    shared = episode_path(output, question)
    paths = [shared]
    if legacy:
        paths.extend(shared.with_stem(f"{shared.stem}-{mode}") for mode in adapter.LEGACY_MODES)
    for path in paths:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    return None


def format_token_usage(episode: dict) -> str:
    usage = episode["usage"]
    prompt = usage["prompt_tokens"]
    completion = usage["completion_tokens"]
    return (
        f"{episode['question']} tokens status={episode['status']} "
        f"prompt_tokens={prompt} completion_tokens={completion} total_tokens={prompt + completion}"
    )


def report(
    output: Path, identity: dict, questions: list[adapter.Question], notes: list[dict], top_k: list[int],
    *, report_dir: Path | None = None,
) -> dict:
    legacy = "prediction_format" not in identity
    rows_by_mode: dict[str, dict[str, list[dict]]] = {mode: {} for mode in identity["modes"]}
    for question in questions:
        episode = read_episode(output, question, legacy=legacy)
        for mode, tier_rows in rows_by_mode.items():
            score = adapter.score_question(question, mode, episode)
            tier_rows.setdefault(question.tier, []).append(score)

    scores = []
    metrics = {}
    for mode, tier_rows in rows_by_mode.items():
        rows = [row for tier_scores in tier_rows.values() for row in tier_scores]
        scores.extend(rows)
        metrics[mode] = {
            "overall": adapter.hit_metrics(rows, top_k),
            "by_tier": {tier: adapter.hit_metrics(tier_scores, top_k) for tier, tier_scores in tier_rows.items()},
        }
    summary = {
        "model": identity["model"], "steps": identity["steps"], "top_k": top_k,
        "max_candidates": identity.get("max_candidates"), "metrics": metrics, "data_notes": notes,
        "benchmark_dir": identity.get("benchmark_dir"), "corpus": identity.get("corpus"),
    }
    if "reference" in metrics:
        summary["benchmarks"] = identity["benchmarks"]
        paths = [ROOT / entry["path"] for entry in identity["benchmarks"]]
        summary["reference_auxiliaries"] = source_manifest(adapter.reference_auxiliary_files(paths))
    destination = report_dir if report_dir is not None else output
    write_json(destination / "scores.json", scores)
    write_json(destination / "summary.json", summary)
    print(json.dumps(metrics, indent=2))
    return summary


def score_modes(mode: str) -> list[str]:
    return list(adapter.LEGACY_MODES) if mode == "both" else [mode]


def reagent_manifest() -> list[dict[str, str]]:
    return source_manifest([path for path in REAGENT_SOURCES if path.is_file()])


def run_benchmark(args: argparse.Namespace, questions: list[adapter.Question], notes: list[dict], sources: list[dict]) -> int:
    from openai import OpenAI

    load_dotenv(RETROENV / ".env", interpolate=False)
    preset = PROVIDERS[args.provider]
    aliyun = args.provider == "aliyun"
    model = args.model or (os.getenv("RETROENV_MODEL_ID") if aliyun else None)
    endpoint = args.endpoint or (os.getenv("RETROENV_MODEL_ENDPOINT") if aliyun else preset.get("endpoint"))
    key_name = args.api_key_env or preset["key"]
    api_key = os.getenv(key_name)
    if not model or not endpoint:
        raise ValueError("Set the provider's model and endpoint using the environment or --model and --endpoint.")
    if not api_key:
        raise ValueError(f"{key_name} is not set.")

    if args.limit is not None:
        questions = questions[:args.limit]
    if not questions:
        raise ValueError("The selection has no benchmark questions.")
    max_candidates = max(args.top_k)
    benchmark = None
    if args.benchmark_dir is not None:
        benchmark = load_benchmark(str(Path(args.benchmark_dir).resolve()), corpus=args.corpus)
    pubchem_cache: dict = {}
    if benchmark is not None:
        from retroenv_openenv.config import _load_pubchem_cache

        cache = os.getenv("RETROENV_PUBCHEM_CACHE") or None
        pubchem_cache = _load_pubchem_cache(Path(cache) if cache else None)

    config = agent.AgentConfig(
        model=model, max_turns=args.max_turns, max_tokens=args.max_tokens,
        temperature=preset.get("temperature"), tool_choice=preset.get("tool_choice", "required"),
        token_param=preset.get("token_param", "max_tokens"), extra_body=dict(preset.get("extra_body") or {}),
    )
    fingerprint = hashlib.sha256(Path(adapter.__file__).read_bytes() + Path(agent.__file__).read_bytes()).hexdigest()
    identity = {
        "benchmarks": sources, "reagent_sources": reagent_manifest(), "steps": args.steps,
        "questions": [question.key for question in questions], "prediction_format": PREDICTION_FORMAT,
        "max_candidates": max_candidates, "provider": args.provider, "endpoint": endpoint, "model": model,
        "max_turns": args.max_turns, "max_tokens": args.max_tokens, "adapter_sha256": fingerprint,
        "benchmark_dir": str(Path(args.benchmark_dir).resolve()) if args.benchmark_dir else None,
        "corpus": args.corpus if benchmark is not None else None,
    }
    manifest = args.output / "identity.json"
    if manifest.exists():
        previous_identity = json.loads(manifest.read_text(encoding="utf-8"))
        previous_identity.pop("modes", None)
        if previous_identity != identity:
            raise ValueError("The output already belongs to a different evaluation. Use a new --output directory.")
    identity["modes"] = score_modes(args.mode)
    write_json(manifest, identity)

    if args.direct:
        hostname = urlsplit(endpoint).hostname
        if hostname is None:
            raise ValueError("The model endpoint must have a hostname.")
        bypass = os.getenv("no_proxy", os.getenv("NO_PROXY", ""))
        if bypass != "*":
            bypass = ",".join(filter(None, (hostname, bypass)))
        os.environ.update(NO_PROXY=bypass, no_proxy=bypass)

    with OpenAI(api_key=api_key, base_url=endpoint, timeout=600, max_retries=4) as llm:
        for question in questions:
            previous = read_episode(args.output, question)
            if previous is not None and previous["status"] == "evaluated":
                continue
            environment = adapter.BenchmarkToolClient(
                question.target, max_candidates, benchmark=benchmark, pubchem_cache=pubchem_cache
            )
            result = agent.run_episode(
                llm, environment, {"prompt": adapter.question_prompt(question.target, max_candidates)}, config,
                system_prompt=adapter.BENCHMARK_PROMPT,
            )
            failed = any(error.startswith("API") for error in result["errors"])
            errors = [error.replace(api_key, "[redacted]") for error in result["errors"]]
            episode = {
                "question": question.key, "target": question.target,
                "status": "api_error" if failed else "evaluated", "errors": errors,
                "submission": environment.submission,
                **{key: result[key] for key in (
                    "auto_emitted", "turns", "tool_calls", "usage", "resolved_models", "transcript",
                )},
            }
            write_json(episode_path(args.output, question), episode)
            for mode in identity["modes"]:
                score = adapter.score_question(question, mode, episode)
                print(f"{question.key} {mode}: {score['status']}, rank={score['match_rank']}", file=sys.stderr)
            print(format_token_usage(episode), file=sys.stderr, flush=True)
            if failed:
                print("\n".join(errors), file=sys.stderr)
                report(args.output, identity, questions, notes, args.top_k)
                return 2
    report(args.output, identity, questions, notes, args.top_k)
    return 0


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return number


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="Count gold questions, roles, and alternatives.")
    run = commands.add_parser("run", help="Run the RetroEnv agent and score ranked predictions.")
    score = commands.add_parser("score", help="Re-score an existing output without model calls.")
    for command in (inspect, run):
        command.add_argument("--benchmark", type=Path, action="append", help="Benchmark JSON file. Repeat to select multiple tiers.")
        command.add_argument("--steps", choices=("final", "all"), default="all", help="Evaluate each step by default.")
        command.add_argument("--entry-id", action="append", help="Restrict to this entry ID. Repeat to select more entries.")
    for command in (run, score):
        command.add_argument("--output", type=Path, required=True)
        command.add_argument(
            "--top-k", type=positive_int, nargs="+", default=list(adapter.DEFAULT_TOP_K),
            help="Ranks to report. The run requests up to the largest rank (default 1 3 5 10).",
        )
        command.add_argument(
            "--mode", choices=(*adapter.MODES, "both"), default="reference" if command is run else None,
            help="Scoring mode. New runs default to reference; both selects all and substrate.",
        )
    score.add_argument("--report-dir", type=Path, help="Write reports here while reading episodes from --output.")
    run.add_argument("--limit", type=positive_int, help="Run the first N questions in input order.")
    run.add_argument("--provider", choices=CHAT_PROVIDERS, default="aliyun")
    run.add_argument("--model")
    run.add_argument("--endpoint")
    run.add_argument("--api-key-env")
    run.add_argument("--direct", action="store_true", help="Add only the model endpoint hostname to NO_PROXY for this run.")
    run.add_argument("--max-turns", type=positive_int, default=16)
    run.add_argument("--max-tokens", type=positive_int, default=4096)
    run.add_argument("--benchmark-dir", type=Path, help="Release directory whose library, stock and PubChem cache tools use.")
    run.add_argument(
        "--corpus", choices=CORPORA, default="all",
        help="Reaction corpus exposed by tools: train-visible or all (default all for benchmarking).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.command != "inspect":
        args.top_k = sorted(set(args.top_k))
    try:
        if args.command != "score":
            paths = args.benchmark or list(DEFAULT_BENCHMARKS)
            sources = source_manifest(paths)
            questions, notes = adapter.load_questions(paths, args.steps)
            if args.entry_id:
                requested = set(args.entry_id)
                questions = [question for question in questions if question.entry_id in requested]
                missing = requested - {question.entry_id for question in questions}
                if missing:
                    raise ValueError(f"No selected step for {', '.join(sorted(missing))}.")
            if args.command == "inspect":
                print(json.dumps(describe(questions, notes), indent=2))
                return 0
            args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / ".benchmark.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.command == "run":
                return run_benchmark(args, questions, notes, sources)
            identity = json.loads((args.output / "identity.json").read_text(encoding="utf-8"))
            paths = recorded_source_paths(identity["benchmarks"])
            identity["benchmarks"] = source_manifest(paths)
            if (
                "reagent_sources" in identity
                and source_manifest(recorded_source_paths(identity["reagent_sources"])) != reagent_manifest()
            ):
                raise ValueError("The benchmark reagent source files changed since this run.")
            if args.mode is not None:
                identity["modes"] = score_modes(args.mode)
            questions, notes = adapter.load_questions(paths, identity["steps"])
            by_key = {question.key: question for question in questions}
            report(
                args.output, identity, [by_key[key] for key in identity["questions"]], notes, args.top_k,
                report_dir=args.report_dir,
            )
    except (KeyError, OSError, ValueError) as error:
        print(f"Benchmark error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
