"""Tests that need the robot's own repos are skipped when those are missing."""

import pytest

from duckbench.paths import MICRODUCK_MCP, MICRODUCK_RL, POLICIES

if not all(p.exists() for p in (MICRODUCK_MCP, MICRODUCK_RL, POLICIES)):
    collect_ignore = ["test_bridge.py", "test_flip.py", "test_kick.py", "test_learners.py", "test_live.py"]


@pytest.fixture(scope="session")
def kick():
    from duckbench.tasks import get_task

    task = get_task("kick")
    return task, task.make_sim()


@pytest.fixture(scope="session")
def flip():
    from duckbench.tasks import get_task

    task = get_task("flip")
    return task, task.make_sim()
