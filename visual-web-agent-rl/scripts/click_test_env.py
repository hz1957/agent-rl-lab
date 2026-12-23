"""Create the local BrowserGym environment for the MiniWoB++ click-test."""

import os
from pathlib import Path

import gymnasium as gym
from browsergym.core.action.highlevel import HighLevelActionSet


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_MINIWOB_DIR = PROJECT / ".local" / "miniwob-plusplus"
TASK_ID = "browsergym/miniwob.click-test"


def make_click_test_env(miniwob_dir, *, max_episode_steps=None):
    pages = miniwob_dir.resolve() / "miniwob" / "html" / "miniwob"
    if not (pages / "click-test.html").is_file():
        raise FileNotFoundError(f"click-test.html not found in {pages}. Set --miniwob-dir to the MiniWoB++ checkout.")
    os.environ["MINIWOB_URL"] = pages.as_uri() + "/"
    # Importing the adapter registers its Gymnasium tasks.
    import browsergym.miniwob  # noqa: F401

    actions = HighLevelActionSet(subsets=["coord"], strict=True, multiaction=False)
    return gym.make(
        TASK_ID,
        headless=True,
        max_episode_steps=max_episode_steps,
        action_mapping=actions.to_python_code,
    )
