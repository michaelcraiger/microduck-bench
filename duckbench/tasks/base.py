"""What a task must provide. Everything else (learners, Claude's loop, scoring, charts, videos) is shared.

A controller is always `act(obs, memory) -> action`, where `memory` is a dict that lasts one attempt.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class Interface:
    """How a neural network sees and drives the task: some continuous moves plus one discrete choice."""

    n_obs: int
    n_moves: int
    n_choices: int
    features: Callable  # (obs, last squashed moves) -> float32 vector of n_obs
    command: Callable  # (moves before tanh, choice) -> action
    hold: int = 1  # controller calls that share one decision


class PracticeEnv(ABC):
    """One simulator with a training reward. Only learners use this; the scorer never does."""

    @abstractmethod
    def reset(self) -> np.ndarray:
        """Start the next practice attempt and return its first features."""

    @abstractmethod
    def step(self, moves, choice) -> tuple:
        """Return (features, reward, ended, info). `info` has True/False outcomes, including `success`."""


@dataclass(frozen=True)
class Frame:
    image: np.ndarray
    caption: str
    speed: str  # shown in the video, e.g. "4x speed"
    done: bool = False  # the attempt is over: show how it went instead of the caption


@dataclass(frozen=True)
class Metric:
    title: str
    unit: str
    value: Callable  # list of episode results -> number, or None if there is too little to say
    limits: tuple = (0, 105)


def percent(key):
    return lambda episodes: 100 * float(np.mean([bool(e.get(key)) for e in episodes]))


class Task(ABC):
    name: str
    title: str
    eval_seeds: range  # never used for practice
    practice_seed: int  # where the seeds of Claude's practice attempts start
    interface: Interface
    metrics: list  # Metric; the first is success
    learner_settings: dict  # algorithm -> settings that differ from the defaults
    film_fps: int
    film_size: tuple  # width, height of one panel

    # ---- running attempts ----
    @abstractmethod
    def make_sim(self): ...

    @abstractmethod
    def episode(self, sim, seed, act, trace=None, repeat=0) -> dict:
        """Run one attempt and return the scorer's result, which has at least `seed` and `success`."""

    @abstractmethod
    def film(self, sim, seed, act) -> tuple:
        """Run one attempt and return (frames, result). The result must equal `episode`'s."""

    @abstractmethod
    def outcome(self, result) -> str:
        """A few words for a video."""

    # ---- for the learners ----
    @abstractmethod
    def practice_env(self, first_seed) -> PracticeEnv: ...

    @abstractmethod
    def make_world_model(self, members): ...

    # ---- for the model that writes code ----
    history_intro = "Your previous versions and what happened in practice:"
    history_outro = "Work out why attempts failed and write an improved complete version."

    @abstractmethod
    def prompt(self) -> str: ...

    @abstractmethod
    def feedback(self, results, traces) -> str:
        """What the author of a controller is told after practice. Text after a TRACE line is dropped for older versions."""

    # ---- for the stress test ----
    changes: dict  # name -> keyword changes to the robot; must include "as trained"

    @abstractmethod
    def random_change(self, seed, scale) -> dict: ...

    @abstractmethod
    def stressed_episode(self, change, seed, act) -> dict: ...
