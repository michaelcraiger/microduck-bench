"""Tasks by name. To add one, subclass `base.Task` and list it here."""

from functools import cache
from importlib import import_module

TASKS = {"kick": "duckbench.tasks.kick.task:KickTask", "flip": "duckbench.tasks.flip.task:FlipTask"}


@cache
def get_task(name):
    module, cls = TASKS[name].split(":")
    return getattr(import_module(module), cls)()
