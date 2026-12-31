"""Bridge between the ReTRACE driver and RetroNova's scoring code.

Must be run with the RetroEnv venv interpreter because it imports
``retroenv`` / ``eval.benchmark_adapter``. Two subcommands:

    questions --out questions.json [--tiers tier0b tier1 tier2]
        Dump the question list (key/tier/target/episode filename) as JSON.

    score --output RUN_DIR --model MODEL [--top-k 1 3]
        Score episodes written by the ReTRACE driver and write
        ``RUN_DIR/scores.json`` + ``RUN_DIR/summary.json`` using
        ``run_benchmarks.report``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4] / "retroenv" / "FineEnvs" / "09-retroenv"
sys.path.insert(0, str(ROOT))  # allow `import eval...` and `retroenv...`

from eval import benchmark_adapter as adapter  # noqa: E402
from eval import run_benchmarks  # noqa: E402
from retroenv.chemistry import stable_hash  # noqa: E402

BENCHMARK_DIR = run_benchmarks.RETROENV / "benchmarks v1.3"
DEFAULT_TIERS = ("tier0b", "tier1", "tier2")
TIER_FILES = {
    "tier0a": "tier0a_anchor.json",
    "tier0b": "tier0b_reactions.json",
    "tier1": "tier1_reactions.json",
    "tier2": "tier2_gold.json",
}


def tier_paths(tiers: list[str]) -> list[Path]:
    paths = []
    for tier in tiers:
        if tier not in TIER_FILES:
            raise SystemExit(f"unknown tier {tier!r}")
        paths.append(BENCHMARK_DIR / TIER_FILES[tier])
    return paths


def cmd_questions(args: argparse.Namespace) -> None:
    paths = tier_paths(args.tiers)
    questions, notes = adapter.load_questions(paths, steps="all")
    rows = [
        {
            "key": q.key,
            "tier": q.tier,
            "entry_id": q.entry_id,
            "step_index": q.step_index,
            "target": q.target,
            "substrate_source": q.substrate_source,
            "episode": f"{q.tier}-{stable_hash(q.key)}.json",
        }
        for q in questions
    ]
    payload = {
        "benchmarks": run_benchmarks.source_manifest(paths),
        "notes": notes,
        "questions": rows,
    }
    text = json.dumps(payload, indent=2)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    else:
        print(text)


def cmd_score(args: argparse.Namespace) -> None:
    output = Path(args.output)
    paths = tier_paths(args.tiers)
    questions, notes = adapter.load_questions(paths, steps="all")
    identity_path = output / "identity.json"
    identity = json.loads(identity_path.read_text(encoding="utf-8")) if identity_path.is_file() else {}
    identity.setdefault("model", args.model)
    identity.setdefault("steps", "all")
    identity.setdefault("prediction_format", "ranked-precursors-v2")
    identity.setdefault("modes", ["all", "substrate"])
    identity.setdefault("max_candidates", 3)
    top_k = args.top_k or [1, 3]
    run_benchmarks.report(output, identity, questions, notes, top_k)
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    for mode in identity["modes"]:
        overall = summary["metrics"][mode]["overall"]
        print(
            f"{mode}: n={overall['questions']} evaluated={overall['evaluated']} "
            f"hit@top3={overall['hit@top3']:.4f} mrr={overall['mrr']:.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    q = sub.add_parser("questions")
    q.add_argument("--tiers", nargs="+", default=list(DEFAULT_TIERS))
    q.add_argument("--out", default=None)
    q.set_defaults(func=cmd_questions)

    s = sub.add_parser("score")
    s.add_argument("--output", required=True)
    s.add_argument("--model", default="qwen3.8-max-0902")
    s.add_argument("--tiers", nargs="+", default=list(DEFAULT_TIERS))
    s.add_argument("--top-k", nargs="+", type=int, default=[1, 3])
    s.set_defaults(func=cmd_score)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
