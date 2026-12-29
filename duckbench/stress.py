"""How well do finished controllers cope with a robot that differs from the one they practised on?"""

import json
from collections import defaultdict

import numpy as np

from duckbench.parallel import run_attempts
from duckbench.paths import RUNS
from duckbench.results import by_run, load_scores


def finished(task, arms):
    """The last scored version of each run."""
    runs = by_run(load_scores(task.name))
    return [run[max(run)] for arm in arms for _, run in sorted(runs[arm].items())]


def stress(task, arms, processes=6, single=20, mixed=30, out=None):
    """`single` starts per single change, `mixed` starts per random mix. The altered robots are the same for everyone."""
    seeds = list(task.eval_seeds)
    robots = [(name, seed, change) for name, change in task.changes.items() for seed in seeds[:single]]
    robots += [(f"random duck x{scale}", seed, task.random_change(seed, scale)) for scale in (1, 2) for seed in seeds[:mixed]]
    jobs = [((name, v), task.name, str(v.path), seed, 0, change) for name, seed, change in robots for v in finished(task, arms)]
    table = defaultdict(lambda: defaultdict(list))
    for (name, version), result in run_attempts(jobs, processes):
        table[name][f"{version.arm}/{version.run}"].append(result)
    (out or RUNS / task.name / "stress.json").write_text(json.dumps(table))
    report(table, arms)


def report(table, arms):
    print(f"{'success':30s}" + "".join(f"{arm:>22s}" for arm in arms))
    for name, runs in table.items():
        means = [
            np.mean(
                [100 * np.mean([e["success"] for e in episodes]) for run, episodes in runs.items() if run.split("/")[0] == arm]
            )
            for arm in arms
        ]
        print(f"{name:30s}" + "".join(f"{m:21.0f}%" for m in means))
