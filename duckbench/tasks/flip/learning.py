"""The backflip as a learning problem: features, practice reward and what the world model has to predict."""

import math

import numpy as np
import torch
import torch.nn.functional as F

from duckbench.learners.world import WorldModel
from duckbench.tasks.base import Interface, PracticeEnv
from duckbench.tasks.flip.sim import CONTROL_DT, END_S, JOINTS, FlipSim

STAND = np.array([-0.458, -0.005, 0.453, 0.349, 0.349])  # hip, knee, ankle, neck, head
HOLD = 2  # control steps per decision
# Features: 0 clock, 1 rotation, 2 rotation rate, 3 accelerometer, 4-8 joint angles, 9-13 last targets
N_FEATURES, N_MOVES = 14, 5


def features(obs, last):
    return np.array(
        [
            obs["time_s"] / 2.5 - 1,
            obs["rotation_deg"] / 180 - 1,
            obs["rate_dps"] / 500,
            min(obs["accel_g"], 10) / 5 - 1,
            *(obs[joint] for joint in JOINTS),
            *last,
        ],
        np.float32,
    )


def command(moves, choice):
    """Joint targets centred on the standing pose. Choice 1 hands over to the balance policy."""
    targets = np.clip(STAND + 2.5 * np.tanh(moves), -2.5, 2.5)
    return ({"balance": True} if choice else {}) | dict(zip(JOINTS, map(float, targets)))


INTERFACE = Interface(N_FEATURES, N_MOVES, n_choices=2, features=features, command=command, hold=HOLD)


class FlipPractice(PracticeEnv):
    def __init__(self, first_seed, height):
        self.sim, self.seed = FlipSim(height), first_seed

    def reset(self):
        self.sim.start(self.seed)
        self.seed += 1
        self.last, self.furthest = np.zeros(N_MOVES), 0.0
        self.inverted = self.landed = False
        return features(self.sim.observe(), self.last)

    def step(self, moves, choice):
        sim, action = self.sim, command(moves, choice)
        for i in range(HOLD):
            if i:
                sim.observe()  # as when scored: the sensors are read every control step
            sim.act(action)
            sim.step()
            if sim.time >= END_S:
                break
        self.last = np.tanh(moves)
        seen = sim.seen
        furthest = min(max(math.degrees(sim.rotation), self.furthest), 360)
        reward = 4 * (furthest - self.furthest) / 360  # turning backward, paid once
        self.furthest = furthest
        feet_first = seen["first_touch"] == ["foot"]
        failed = seen["bad_inversion"] or (seen["first_touch"] is not None and not feet_first)
        if seen["airborne_inverted"] and not self.inverted and not failed:
            self.inverted = True
            reward += 2
        if feet_first and not self.landed:
            self.landed = True
            if self.inverted:
                reward += 3 * math.exp(-(((seen["touchdown_rot"] - 350) / 40) ** 2))
        if self.landed and self.inverted:
            reward += 0.1 * (sim.standing_s > 0) + 0.02 * math.cos(sim.rotation)
        out_of_time = sim.time >= END_S - 1e-6
        success = bool(out_of_time and sim.result()["success"])
        if failed:
            reward -= 1
        elif success:
            reward += 10
        info = dict(success=success, inverted=seen["airborne_inverted"] and not seen["bad_inversion"], feet_first=feet_first)
        return features(sim.observe(), self.last), reward, out_of_time or failed, info


class FlipWorld(WorldModel):
    """The only outcome is the end of the attempt. The clock and the last targets are known exactly."""

    predicted = [1, 2, 3, 4, 5, 6, 7, 8]

    def __init__(self, members):
        super().__init__(members, N_FEATURES + N_MOVES + 1, n_outcomes=1)

    def encode_choice(self, choice):
        return choice[..., None].float()

    def loss(self, obs, moves, choice, reward, following, ended):
        mean, log_std, logits = self(obs, moves, choice)
        return self.gaussian_loss(mean, log_std, obs, following, reward).sum(-1).mean() + F.binary_cross_entropy_with_logits(
            logits[..., 0], ended
        )

    @torch.no_grad()
    def imagine(self, obs, moves, choice):
        (obs, moves), mean, change, outcome = self.sample(obs, moves, choice)
        following = obs.clone()
        following[:, self.predicted] += change[:, :-1]
        following[:, 0] += HOLD * CONTROL_DT / 2.5
        following[:, 3] = following[:, 3].clamp(-1, 1)
        following[:, 9:] = moves
        ended = outcome[:, 0] | (following[:, 0] >= 1 - 1e-4)
        return len(obs), mean[:, -1].clamp(-1.5, 12), following, ended.float()
