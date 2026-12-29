"""Run attempts on several processes, one simulator each."""

import multiprocessing as mp

from duckbench.controllers import load_controller
from duckbench.tasks import get_task

_sims = {}


def _attempt(job):
    label, task_name, path, seed, repeat, change = job
    task = get_task(task_name)
    if change is None and task_name not in _sims:
        _sims[task_name] = task.make_sim()
    try:
        act = load_controller(path, task, seed + 100_000 * repeat)
        if change is None:
            result = task.episode(_sims[task_name], seed, act, repeat=repeat)
        else:
            result = task.stressed_episode(change, seed, act)
    except FileNotFoundError:
        raise
    except Exception as e:  # a broken controller fails its attempt, not the whole run
        result = dict(seed=seed, success=False, reason=f"controller error: {e!r}"[:200])
    return label, dict(result, repeat=repeat)


def run_attempts(jobs, processes):
    """jobs: (label, task name, controller path, seed, repeat, change or None). Yields (label, result) as they finish."""
    with mp.get_context("spawn").Pool(min(processes, len(jobs))) as pool:
        yield from pool.imap_unordered(_attempt, jobs)
