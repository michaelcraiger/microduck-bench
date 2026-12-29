"""Train one run of one algorithm on any task."""

from dataclasses import asdict, replace

from duckbench.learners import ppo, sac
from duckbench.learners.practice import Practice
from duckbench.paths import RUNS

ALGORITHMS = {"ppo": ppo.Settings(), "sac": sac.Settings(), "sac-model": sac.Settings(world_model=True)}


def train(task, algorithm, run, attempts, minutes, arm=None, overrides=None, out=None):
    """`arm` names the folder, for comparing settings of one algorithm."""
    settings = replace(ALGORITHMS[algorithm], **{**task.learner_settings.get(algorithm, {}), **(overrides or {})})
    arm = arm or algorithm
    practice = Practice(
        task, arm, run, attempts, minutes, out or RUNS / task.name / arm / str(run), asdict(settings), settings.workers
    )
    if algorithm == "ppo":
        ppo.train(practice, task.interface, settings)
    else:
        sac.train(practice, task.interface, settings, lambda: task.make_world_model(settings.members))
