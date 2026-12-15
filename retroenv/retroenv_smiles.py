"""Run one RetroEnv model episode for a user-supplied target SMILES."""

import argparse
import json
import os
from pathlib import Path


DEFAULT_BENCHMARK_DIR = (
    Path(__file__).resolve().parent / "FineEnvs/09-retroenv/data/release/RetroEnv-Curated"
)


class LocalTools:
    def __init__(self, session):
        self.session = session

    def openai_tools(self):
        from retroenv.tools import openai_tools

        return openai_tools(self.session.toolset)

    def call(self, name, arguments):
        from retroenv_openenv.client import ToolOutcome

        try:
            result = getattr(self.session, name)(**arguments)
        except (TypeError, ValueError) as exc:
            return ToolOutcome(name, {}, self.session.done, None, str(exc))
        score = result.get("score") or {}
        return ToolOutcome(name, result, self.session.done, score.get("reward"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smiles", required=True, help="Target molecule as SMILES")
    parser.add_argument("--model", required=True, help="Model ID served by the provider")
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK_DIR)
    parser.add_argument("--stock-id", default="paroutes-archive-leaves")
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--max-turns", type=int, default=16)
    parser.add_argument("--endpoint", help="OpenAI-compatible chat URL. Omit to use OpenAI Responses.")
    parser.add_argument("--api-key-env", help="Environment variable holding the endpoint's API key")
    parser.add_argument("--output", type=Path, help="Write the complete episode as UTF-8 JSON")
    args = parser.parse_args()

    if args.max_depth < 1 or args.max_turns < 1:
        parser.error("--max-depth and --max-turns must be positive")
    if not (args.benchmark_dir / "library" / "reactions.jsonl.gz").is_file():
        parser.error(f"--benchmark-dir is missing the reaction library: {args.benchmark_dir}")
    key_name = args.api_key_env or (None if args.endpoint else "OPENAI_API_KEY")
    api_key = os.getenv(key_name) if key_name else "unused"
    if not api_key:
        parser.error(f"set {key_name} for the selected endpoint")

    from openai import OpenAI
    from retroenv.benchmark import load_benchmark
    from retroenv.chemistry import ChemistryError, canonicalize_smiles
    from retroenv.models import RetroTask
    from retroenv_openenv import agent, agent_responses

    try:
        target = canonicalize_smiles(args.smiles)
    except ChemistryError as exc:
        parser.error(str(exc))

    benchmark = load_benchmark(str(args.benchmark_dir.resolve()))
    if args.stock_id not in benchmark.store.stock_ids():
        parser.error(f"unknown --stock-id {args.stock_id!r}; available: {benchmark.store.stock_ids()}")
    task = RetroTask(
        task_id="custom_smiles",
        split="custom",
        target_smiles=target,
        stock_id=args.stock_id,
        max_depth=args.max_depth,
        reference_routes=(),
    )
    session = benchmark.session()
    opening = session.reset(task, benchmark.store.stock(args.stock_id))
    tools = LocalTools(session)

    with OpenAI(base_url=args.endpoint, api_key=api_key) as llm:
        if args.endpoint:
            config = agent.AgentConfig(model=args.model, max_turns=args.max_turns)
            result = agent.run_episode(llm, tools, opening, config)
        else:
            config = agent_responses.ResponsesConfig(model=args.model, max_turns=args.max_turns)
            result = agent_responses.run_episode(llm, tools, opening, config)

    output = json.dumps({"target_smiles": target, "model": args.model, **result}, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
        print(f"valid={result['valid']} reward={result['reward']} tool_calls={result['tool_calls']}")
        print(f"Episode: {args.output}")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
