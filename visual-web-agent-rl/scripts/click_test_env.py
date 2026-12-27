"""Create local BrowserGym environments for MiniWoB++ tasks."""

import os
from pathlib import Path

import gymnasium as gym
from browsergym.core.action.highlevel import HighLevelActionSet


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_MINIWOB_DIR = PROJECT / ".local" / "miniwob-plusplus"
TASK_ID = "browsergym/miniwob.click-test"
TASK_PREFIX = "browsergym/miniwob."


def register_miniwob_tasks(miniwob_dir):
    pages = miniwob_dir.resolve() / "miniwob" / "html" / "miniwob"
    if not pages.is_dir():
        raise FileNotFoundError(f"{pages} not found. Set --miniwob-dir to the MiniWoB++ checkout.")
    os.environ["MINIWOB_URL"] = pages.as_uri() + "/"
    # Importing the adapter registers its Gymnasium tasks.
    import browsergym.miniwob  # noqa: F401

    return pages


def list_miniwob_tasks(miniwob_dir):
    pages = register_miniwob_tasks(miniwob_dir)
    names = sorted(task_id.removeprefix(TASK_PREFIX) for task_id in gym.registry if task_id.startswith(TASK_PREFIX))
    missing = [name for name in names if not (pages / f"{name}.html").is_file()]
    if missing:
        raise FileNotFoundError(f"Registered MiniWoB++ pages are missing under {pages}: {', '.join(missing)}")
    return names


def make_miniwob_env(miniwob_dir, task_name, *, max_episode_steps=None):
    pages = register_miniwob_tasks(miniwob_dir)
    task_id = f"{TASK_PREFIX}{task_name}"
    if task_id not in gym.registry:
        raise ValueError(f"Unknown MiniWoB++ task: {task_name}")
    task_page = pages / f"{task_name}.html"
    if not task_page.is_file():
        raise FileNotFoundError(f"Missing MiniWoB++ page: {task_page}")
    actions = HighLevelActionSet(subsets=["coord"], strict=True, multiaction=False)
    return gym.make(
        task_id,
        headless=True,
        max_episode_steps=max_episode_steps,
        action_mapping=actions.to_python_code,
    )


def make_click_test_env(miniwob_dir, *, max_episode_steps=None):
    return make_miniwob_env(miniwob_dir, "click-test", max_episode_steps=max_episode_steps)
