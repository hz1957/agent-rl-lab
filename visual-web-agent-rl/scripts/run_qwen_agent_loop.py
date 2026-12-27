"""Run a Qwen3-VL agent with coordinate and keyboard tools on MiniWoB++."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

from PIL import Image

from click_test_env import DEFAULT_MINIWOB_DIR, PROJECT, make_miniwob_env
from miniwob_actions import ACTION_SCHEMA, TOOL_INSTRUCTIONS, parse_action
from run_qwen_click_test import MODEL, OPTIONS, request_action


TASKS = ("click-test", "click-button-sequence", "enter-text")


def has_focused_editor(env):
    editor = env.unwrapped.page.locator("input:focus, textarea:focus, [contenteditable]:focus")
    return editor.count() > 0 and editor.first.is_editable(timeout=1000)


def save_screenshot(observation, output_dir, index):
    screenshot = Image.fromarray(observation["screenshot"])
    path = output_dir / f"frame-{index:02d}.png"
    screenshot.save(path)
    return path, screenshot.size


def run_episode(env, args):
    started = perf_counter()
    observation, _ = env.reset(seed=args.seed)
    reset_seconds = perf_counter() - started
    goal = observation["goal"]
    screenshot_path, screenshot_size = save_screenshot(observation, args.output_dir, 0)
    history = []
    report = {
        "task": f"browsergym/miniwob.{args.task}",
        "seed": args.seed,
        "goal": goal,
        "model": args.model,
        "model_options": OPTIONS,
        "max_steps": args.max_steps,
        "reset_seconds": reset_seconds,
        "steps": [],
        "reward": 0.0,
        "terminated": False,
        "truncated": False,
        "stop_reason": "step_limit",
    }

    for index in range(1, args.max_steps + 1):
        started = perf_counter()
        type_available = has_focused_editor(env)
        focus_seconds = perf_counter() - started
        type_state = (
            "type is available: an editable field is focused."
            if type_available
            else "type is unavailable: no editable field is focused."
        )
        prompt = (
            f"Task: {goal}\n"
            f"Current browser tool state: {type_state}\n"
            f"Prior actions in this episode, in order: {json.dumps(history)}.\n"
            f"{TOOL_INSTRUCTIONS}"
        )
        step = {
            "step": index,
            "prompt": prompt,
            "screenshot": screenshot_path.name,
            "screenshot_size": list(screenshot_size),
            "type_available": type_available,
            "focus_seconds": focus_seconds,
        }
        report["steps"].append(step)
        started = perf_counter()
        try:
            response = request_action(
                args.ollama_url, args.model, prompt, screenshot_path, schema=ACTION_SCHEMA
            )
            raw_output = response["message"]["content"]
        except (OSError, ValueError, KeyError, TypeError) as error:
            step["error"] = str(error)
            report["stop_reason"] = "inference_error"
            break
        finally:
            step["model_request_seconds"] = perf_counter() - started

        step.update(
            model_output=raw_output,
            prompt_tokens=response.get("prompt_eval_count"),
            output_tokens=response.get("eval_count"),
            inference_duration_ns=response.get("total_duration"),
        )
        try:
            decision, action = parse_action(raw_output, screenshot_size)
        except (TypeError, ValueError) as error:
            step["error"] = str(error)
            report["stop_reason"] = "invalid_model_output"
            break

        if decision["action"] == "type" and not type_available:
            error = "Cannot type without focus on an editable field."
            step.update(decision=decision, executed=False, action_error=error, next_screenshot=screenshot_path.name)
            history.append({"attempt": decision, "error": error})
            print(f"Step {index}: {error}", file=sys.stderr, flush=True)
            continue

        started = perf_counter()
        observation, reward, terminated, truncated, _ = env.step(action)
        env_step_seconds = perf_counter() - started
        screenshot_path, screenshot_size = save_screenshot(observation, args.output_dir, index)
        action_error = observation["last_action_error"]
        step.update(
            decision=decision,
            action=action,
            executed=not action_error,
            reward=float(reward),
            terminated=bool(terminated),
            truncated=bool(truncated),
            action_error=action_error,
            env_step_seconds=env_step_seconds,
            next_screenshot=screenshot_path.name,
        )
        report["reward"] += step["reward"]
        report["terminated"] = step["terminated"]
        report["truncated"] = step["truncated"]
        print(f"Step {index}: {action}, reward={reward}", file=sys.stderr, flush=True)

        if action_error:
            report["stop_reason"] = "action_error"
            break
        if terminated or truncated:
            report["stop_reason"] = "terminated" if terminated else "truncated"
            break
        history.append(decision)

    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--miniwob-dir", type=Path, default=DEFAULT_MINIWOB_DIR)
    parser.add_argument("--task", default="click-button-sequence", help="Registered MiniWoB++ task name")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / ".local" / "qwen-agent-loop")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=4)
    args = parser.parse_args()
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        env = make_miniwob_env(args.miniwob_dir, args.task)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    try:
        report = run_episode(env, args)
    finally:
        env.close()

    report_text = json.dumps(report, indent=2)
    (args.output_dir / "report.json").write_text(report_text + "\n", encoding="utf-8")
    print(report_text)
    return int(report["stop_reason"] in {"inference_error", "invalid_model_output", "action_error"})


if __name__ == "__main__":
    raise SystemExit(main())
