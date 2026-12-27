"""Use Qwen3-VL-4B-Instruct to predict one click from a MiniWoB++ screenshot."""

import argparse
import base64
import json
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image

from click_test_env import DEFAULT_MINIWOB_DIR, PROJECT, TASK_ID, make_click_test_env


MODEL = "qwen3-vl:4b-instruct"
COORDINATE_MAX = 1000
POINT_SCHEMA = {
    "type": "object",
    "properties": {
        axis: {"type": "integer", "minimum": 0, "maximum": COORDINATE_MAX}
        for axis in ("x", "y")
    },
    "required": ["x", "y"],
    "additionalProperties": False,
}
OPTIONS = {"temperature": 0, "num_ctx": 4096, "num_predict": 128}


def request_action(ollama_url, model, prompt, screenshot_path, *, schema=POINT_SCHEMA):
    payload = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": prompt,
            "images": [base64.b64encode(screenshot_path.read_bytes()).decode("ascii")],
        }],
        "format": schema,
        "options": OPTIONS,
        "stream": False,
    }
    request = Request(
        f"{ollama_url.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=180) as response:
        return json.load(response)


def parse_click_point(point, screenshot_size, *, with_target=False):
    expected_keys = {"x", "y", "target"} if with_target else {"x", "y"}
    if (
        not isinstance(point, dict)
        or point.keys() != expected_keys
        or any(type(point[axis]) is not int or not 0 <= point[axis] <= COORDINATE_MAX for axis in ("x", "y"))
    ):
        raise ValueError(f"expected fields {sorted(expected_keys)} with integer coordinates in [0, 1000]")
    if with_target:
        target = point["target"]
        if not isinstance(target, str) or not target.strip() or len(target) > 64:
            raise ValueError("expected target to be a non-empty description of at most 64 characters")
    width, height = screenshot_size
    x = round(point["x"] * (width - 1) / COORDINATE_MAX)
    y = round(point["y"] * (height - 1) / COORDINATE_MAX)
    return point, x, y


def parse_click(raw_output, screenshot_size):
    return parse_click_point(json.loads(raw_output), screenshot_size)


def run_episode(env, args):
    observation, _ = env.reset(seed=args.seed)
    screenshot = Image.fromarray(observation["screenshot"])
    screenshot_path = args.output_dir / "initial.png"
    screenshot.save(screenshot_path)
    prompt = (
        f"Task: {observation['goal']}\n"
        'Choose one click in the screenshot. Return only JSON of the form {"x": integer, "y": integer}. '
        "Use normalized coordinates from 0 to 1000 across the full screenshot, "
        "with (0, 0) at the top left and (1000, 1000) at the bottom right."
    )
    report = {
        "task": TASK_ID,
        "seed": args.seed,
        "model": args.model,
        "goal": observation["goal"],
        "prompt": prompt,
        "screenshot": screenshot_path.name,
        "screenshot_size": list(screenshot.size),
        "model_options": OPTIONS,
        "reward": None,
    }
    try:
        response = request_action(args.ollama_url, args.model, prompt, screenshot_path)
    except OSError as error:
        return dict(report, status="inference_error", error=str(error))

    raw_output = response["message"]["content"]
    report.update(
        model_output=raw_output,
        prompt_tokens=response.get("prompt_eval_count"),
        output_tokens=response.get("eval_count"),
        inference_duration_ns=response.get("total_duration"),
    )
    try:
        point, x, y = parse_click(raw_output, screenshot.size)
    except ValueError as error:
        return dict(report, status="invalid_model_output", error=str(error))

    action = f"mouse_click({x}, {y})"
    observation, reward, terminated, truncated, _ = env.step(action)
    Image.fromarray(observation["screenshot"]).save(args.output_dir / "final.png")
    return dict(
        report,
        status="action_error" if observation["last_action_error"] else "executed",
        predicted_point=point,
        screenshot_click={"x": x, "y": y},
        action=action,
        reward=float(reward),
        terminated=bool(terminated),
        truncated=bool(truncated),
        action_error=observation["last_action_error"],
        final_screenshot="final.png",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--miniwob-dir", type=Path, default=DEFAULT_MINIWOB_DIR)
    parser.add_argument("--model", default=MODEL, help="Ollama model tag for Qwen3-VL-4B-Instruct")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / ".local" / "qwen-click-test")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    env = make_click_test_env(args.miniwob_dir)
    try:
        report = run_episode(env, args)
    finally:
        env.close()

    report_text = json.dumps(report, indent=2)
    (args.output_dir / "report.json").write_text(report_text + "\n", encoding="utf-8")
    print(report_text)
    return 0 if report["status"] == "executed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
