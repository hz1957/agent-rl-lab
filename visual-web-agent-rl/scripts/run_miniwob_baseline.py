"""Evaluate a frozen Qwen agent on MiniWoB++ tasks and seeds."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
from statistics import mean
import subprocess
import sys
from time import perf_counter

from click_test_env import DEFAULT_MINIWOB_DIR, PROJECT, list_miniwob_tasks
from miniwob_actions import ARGUMENTS
from run_qwen_agent_loop import MODEL, OPTIONS, TASKS


AGENT_SCRIPT = Path(__file__).with_name("run_qwen_agent_loop.py")
SCORABLE_STOPS = {"terminated", "truncated", "step_limit", "invalid_model_output"}


def stop_worker(process, log):
    if process.poll() is not None:
        return
    if os.name == "nt":
        # The PID belongs to the worker started for this episode.
        try:
            subprocess.run(
                ["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if process.poll() is None:
        process.kill()
    process.wait(timeout=5)


def run_case(args, task, seed):
    relative_dir = Path(task) / f"seed-{seed}"
    case_dir = args.output_dir / relative_dir
    case_dir.mkdir(parents=True)
    command = [
        sys.executable, str(AGENT_SCRIPT),
        "--task", task,
        "--seed", str(seed),
        "--miniwob-dir", str(args.miniwob_dir),
        "--model", args.model,
        "--ollama-url", args.ollama_url,
        "--max-steps", str(args.max_steps),
        "--output-dir", str(case_dir),
    ]
    result = {"task": task, "seed": seed, "log": (relative_dir / "runner.log").as_posix()}
    started = perf_counter()
    with (case_dir / "runner.log").open("wb") as log:
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, start_new_session=os.name != "nt"
        )
        try:
            exit_code = process.wait(timeout=args.episode_timeout)
        except subprocess.TimeoutExpired:
            stop_worker(process, log)
            return dict(result, status="episode_timeout", wall_seconds=perf_counter() - started)
        except KeyboardInterrupt:
            stop_worker(process, log)
            raise

    result.update(wall_seconds=perf_counter() - started, exit_code=exit_code)
    try:
        report = json.loads((case_dir / "report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return dict(result, status="worker_error", error=str(error))

    stop_reason = report["stop_reason"]
    status = stop_reason
    if stop_reason in SCORABLE_STOPS:
        status = "success" if report["terminated"] and report["reward"] > 0 else "task_failure"
    steps = report["steps"]
    return dict(
        result,
        status=status,
        stop_reason=stop_reason,
        report=(relative_dir / "report.json").as_posix(),
        reward=report["reward"],
        llm_calls=len(steps),
        browser_actions=sum(step.get("executed", False) for step in steps),
        tool_counts=dict(Counter(step["decision"]["action"] for step in steps if step.get("executed"))),
        model_seconds=sum(step["model_request_seconds"] for step in steps),
        env_seconds=report["reset_seconds"] + sum(
            step["focus_seconds"] + step.get("env_step_seconds", 0) for step in steps
        ),
    )


def summarize(results):
    scored = [item for item in results if item["status"] in {"success", "task_failure"}]
    successes = sum(item["status"] == "success" for item in scored)
    summary = {
        "episodes": len(results),
        "scored": len(scored),
        "successes": successes,
        "task_failures": len(scored) - successes,
        "run_errors": len(results) - len(scored),
        "success_rate": successes / len(scored) if scored else None,
    }
    tool_counts = Counter()
    for item in results:
        tool_counts.update(item.get("tool_counts", {}))
    summary["tool_counts"] = dict(tool_counts)
    for metric in ("llm_calls", "browser_actions", "model_seconds", "env_seconds", "wall_seconds"):
        summary[f"mean_{metric}"] = mean(item[metric] for item in scored) if scored else None
    return summary


def summary_table(by_task):
    rows = [
        "| Task | Scored | Passed | Run errors | Success rate | LLM calls | Browser actions | Model (s) | Env (s) | Wall (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for task, item in by_task.items():
        rate = f"{item['success_rate']:.0%}" if item["scored"] else "—"
        averages = [
            f"{item[f'mean_{metric}']:.2f}" if item["scored"] else "—"
            for metric in ("llm_calls", "browser_actions", "model_seconds", "env_seconds", "wall_seconds")
        ]
        rows.append(
            f"| {task} | {item['scored']} | {item['successes']} | {item['run_errors']} | {rate} | "
            + " | ".join(averages) + " |"
        )
    return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", default=TASKS, help="Registered task names, or 'all'")
    parser.add_argument("--list-tasks", action="store_true", help="Print registered tasks and exit")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--miniwob-dir", type=Path, default=DEFAULT_MINIWOB_DIR)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--episode-timeout", type=float, default=120)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / ".local" / f"baseline-{stamp}")
    args = parser.parse_args()
    try:
        available = list_miniwob_tasks(args.miniwob_dir)
    except OSError as error:
        parser.error(str(error))
    if args.list_tasks:
        print("\n".join(available))
        return 0
    if args.tasks == ["all"]:
        args.tasks = available
    unknown = sorted(set(args.tasks) - set(available))
    if unknown:
        parser.error(f"Unknown tasks: {', '.join(unknown)}")
    if args.max_steps < 1 or not math.isfinite(args.episode_timeout) or args.episode_timeout <= 0:
        parser.error("--max-steps and --episode-timeout must be positive, finite values")
    if len(set(args.tasks)) != len(args.tasks) or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("tasks must be unique, and seeds must be unique non-negative integers")
    try:
        args.output_dir.mkdir(parents=True)
    except FileExistsError:
        parser.error("--output-dir must name a new directory so old results are preserved")

    results = []
    by_task = {task: summarize([]) for task in args.tasks}
    for task in args.tasks:
        for seed in args.seeds:
            result = run_case(args, task, seed)
            results.append(result)
            by_task[task] = summarize([item for item in results if item["task"] == task])
            summary = {
                "model": args.model,
                "model_options": OPTIONS,
                "tools": list(ARGUMENTS),
                "tasks": list(args.tasks),
                "seeds": args.seeds,
                "max_steps": args.max_steps,
                "episode_timeout_seconds": args.episode_timeout,
                "by_task": by_task,
                "overall": summarize(results),
                "episodes": results,
            }
            (args.output_dir / "summary.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )
            table = summary_table({**by_task, "Overall": summary["overall"]})
            (args.output_dir / "summary.md").write_text(table + "\n", encoding="utf-8")
            print(f"{task} seed={seed}: {result['status']} ({result['wall_seconds']:.1f}s)", flush=True)

    print(f"\n{table}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
