"""Verify BrowserGym and MiniWoB++ with scripted coordinate clicks."""

import argparse
import importlib.metadata
import json
from pathlib import Path

from PIL import Image

from click_test_env import DEFAULT_MINIWOB_DIR, PROJECT, TASK_ID, make_click_test_env

SEED = 0
STEP_LIMIT = 2


def run_episode(env, name, output_dir, *, hit_button):
    observation, _ = env.reset(seed=SEED)
    goal = observation["goal"]
    screenshot = Image.fromarray(observation["screenshot"])
    screenshot.save(output_dir / f"{name}-initial.png")
    page = env.unwrapped.page
    # The test script may inspect the DOM to compute a known-correct click.
    button = page.get_by_role("button", name="Click Me!", exact=True)
    box = button.bounding_box()
    viewport = page.viewport_size
    if box is None or viewport is None:
        raise RuntimeError("click-test did not reset to a visible button in a fixed viewport")

    # BrowserGym expects coordinates in screenshot pixels. Playwright's
    # bounding box uses CSS pixels, and MiniWoB++ scales up its screenshots.
    scale_x = screenshot.width / viewport["width"]
    scale_y = screenshot.height / viewport["height"]
    if hit_button:
        x = round((box["x"] + box["width"] / 2) * scale_x)
        y = round((box["y"] + box["height"] / 2) * scale_y)
    else:
        # A point on the opposite edge of the viewport, outside the button.
        x, y = screenshot.width - 2, screenshot.height - 2
        inside_x = box["x"] <= x / scale_x < box["x"] + box["width"]
        inside_y = box["y"] <= y / scale_y < box["y"] + box["height"]
        if inside_x and inside_y:
            raise RuntimeError("the expected miss coordinate overlaps the button")

    if not (0 <= x < screenshot.width and 0 <= y < screenshot.height):
        raise RuntimeError("click coordinate is outside the screenshot")
    action = f"mouse_click({x}, {y})"
    steps = []
    for _ in range(STEP_LIMIT):
        observation, reward, terminated, truncated, _ = env.step(action)
        steps.append({
            "action": action,
            "reward": float(reward),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "action_error": observation["last_action_error"],
        })
        if terminated or truncated:
            break

    Image.fromarray(observation["screenshot"]).save(output_dir / f"{name}-final.png")
    return {
        "episode": name,
        "goal": goal,
        "screenshot_size": list(screenshot.size),
        "viewport_css_size": viewport,
        "button_css_box": box,
        "steps": steps,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--miniwob-dir", type=Path, default=DEFAULT_MINIWOB_DIR)
    parser.add_argument("--output-dir", type=Path, default=PROJECT / ".local" / "click-test")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    env = make_click_test_env(args.miniwob_dir, max_episode_steps=STEP_LIMIT)
    try:
        episodes = [
            run_episode(env, "hit", args.output_dir, hit_button=True),
            run_episode(env, "miss", args.output_dir, hit_button=False),
            run_episode(env, "hit-after-reset", args.output_dir, hit_button=True),
        ]
        report = {
            "task": TASK_ID,
            "seed": SEED,
            "versions": {
                "browsergym-miniwob": importlib.metadata.version("browsergym-miniwob"),
                "playwright": importlib.metadata.version("playwright"),
                "chromium": env.unwrapped.page.context.browser.version,
            },
            "episodes": episodes,
        }
        report_text = json.dumps(report, indent=2)
        (args.output_dir / "report.json").write_text(report_text + "\n", encoding="utf-8")
        print(report_text)

        expected_outcomes = {
            "hit": [(1, True, False)],
            "miss": [(0, False, False), (0, False, True)],
            "hit-after-reset": [(1, True, False)],
        }
        for episode in episodes:
            for step in episode["steps"]:
                if step["action_error"]:
                    raise RuntimeError(f"{episode['episode']}: {step['action_error']}")
            outcome = [
                (step["reward"], step["terminated"], step["truncated"])
                for step in episode["steps"]
            ]
            if outcome != expected_outcomes[episode["episode"]]:
                raise RuntimeError(f"unexpected outcome in {episode['episode']}: {outcome}")
        if any(episode["button_css_box"] != episodes[0]["button_css_box"] for episode in episodes[1:]):
            raise RuntimeError("reset with the same seed should reproduce the button location")
        print("PASS: reset, screenshot, correct clicks, and zero-reward control")
    finally:
        env.close()


if __name__ == "__main__":
    main()
