"""The kick as a learning problem: features, practice reward and what the world model has to predict."""

import math

import numpy as np
import torch
import torch.nn.functional as F

from duckbench.learners.world import WorldModel
from duckbench.tasks.base import Interface, PracticeEnv
from duckbench.tasks.kick.sim import DECIDE_EVERY, KickSim, quiet, to_body

KICKS = None, "left", "right"
# Features: 0 ball known, 1 ball visible, 2-3 ball forward/left (x3), 4 distance, 5-6 sin/cos of its direction,
# 7 age of the sighting, 8 ball speed, 9 head tilt, 10-11 last walk command, 12 clock
N_FEATURES = 13


def features(obs, last):
    known = obs["ball_forward_m"] is not None
    forward, left = (obs["ball_forward_m"], obs["ball_left_m"]) if known else (0.0, 0.0)
    direction = math.atan2(left, forward) if known else 0.0
    return np.array(
        [
            known,
            obs["ball_visible"],
            3 * np.clip(forward, -1.5, 1.5),
            3 * np.clip(left, -1.5, 1.5),
            math.hypot(forward, left),
            math.sin(direction),
            math.cos(direction) if known else 0.0,
            min(obs["ball_age_s"] or 0, 5) / 5,
            min(obs["ball_speed_mps"] or 0, 1),
            2 * obs["head_down"],
            last[0],
            last[1],
            min(obs["time_s"], 60) / 60,
        ],
        np.float32,
    )


def command(moves, choice):
    speed, turn, head = np.tanh(moves)
    return dict(vx=0.3 * speed, wz=1.5 * turn, head_down=0.3 * (head + 1), kick=KICKS[choice])


INTERFACE = Interface(N_FEATURES, n_moves=3, n_choices=3, features=features, command=command)


class KickPractice(PracticeEnv):
    """The reward may use the true ball position; the policy never sees it."""

    def __init__(self, first_seed):
        self.sim, self.seed = KickSim(camera=False), first_seed

    def reset(self):
        self.sim.start(self.seed)
        self.seed += 1
        self.last, self.closeness = np.zeros(3), self._closeness()
        return features(self.sim.observe(), self.last)

    def _closeness(self):
        """Highest when the ball lies where a kick connects."""
        x, y, yaw = self.sim.pose()
        ball = self.sim.ball()
        forward, left = to_body(ball[0] - x, ball[1] - y, yaw)
        return -5 * math.hypot(forward - 0.08, abs(left) - 0.042) - abs(math.atan2(left, forward)) / math.pi

    def step(self, moves, choice):
        sim = self.sim
        with quiet():
            sim.act(**command(moves, choice))
            sim.tick()
            ticks = 1
            while not sim.score["done"] and (ticks < DECIDE_EVERY or sim.policy.behavior_mode):
                sim.tick()
                ticks += 1
        self.last, before, self.closeness = np.tanh(moves), self.closeness, self._closeness()
        reward = -0.01  # no charge for a missed kick: it taught 2 of 3 early runs never to kick
        if sim.score["success"]:
            reward += 10
        elif sim.score["reason"] == "fell":
            reward -= 5
        else:
            reward += np.clip(self.closeness - before, -1, 1)
        info = dict(success=sim.score["success"], fell=sim.score["reason"] == "fell")
        return features(sim.observe(), self.last), reward, sim.score["done"], info


def fill_direction(obs):
    """Features 4-6 are arithmetic on the ball position, so they are computed, not learned."""
    forward, left = obs[:, 2] / 3, obs[:, 3] / 3
    distance = torch.hypot(forward, left)
    safe = distance.clamp(min=1e-6)
    obs[:, 4], obs[:, 5], obs[:, 6] = distance, left / safe * obs[:, 0], forward / safe * obs[:, 0]
    return obs


class KickWorld(WorldModel):
    """Outcomes: 0 ball known, 1 ball visible, 2 kicked it, 3 ended without."""

    predicted = [2, 3, 7, 8, 9, 12]
    log_std_limits = (-3, 2)

    def __init__(self, members):
        super().__init__(members, N_FEATURES + 3 + len(KICKS), n_outcomes=4)

    def encode_choice(self, choice):
        return F.one_hot(choice, len(KICKS)).float()

    def fit_scale(self, data):
        going = data[5] < 0.5  # after an end the "next" features belong to another attempt
        super().fit_scale([column[going] for column in data])

    def loss(self, obs, moves, choice, reward, following, ended):
        mean, log_std, logits = self(obs, moves, choice)
        won, going = (reward > 5).float(), 1 - ended
        weight = torch.cat([going[..., None].expand(*going.shape, len(self.predicted)), (1 - won)[..., None]], -1)
        loss = (weight * self.gaussian_loss(mean, log_std, obs, following, reward)).sum(-1).mean()
        for i, (target, counts) in enumerate(
            ((following[..., 0], going), (following[..., 1], going), (won, torch.ones_like(ended)), (ended, 1 - won))
        ):
            loss = loss + (F.binary_cross_entropy_with_logits(logits[..., i], target, reduction="none") * counts).mean()
        return loss

    @torch.no_grad()
    def imagine(self, obs, moves, choice):
        (obs, moves), mean, change, outcome = self.sample(obs, moves, choice)
        following = torch.zeros_like(obs)
        following[:, self.predicted] = obs[:, self.predicted] + change[:, :-1]
        known = ((obs[:, 0] > 0.5) | outcome[:, 0]).float()
        following[:, 0], following[:, 1] = known, known * outcome[:, 1]
        following[:, 2:4] = following[:, 2:4].clamp(-4.5, 4.5) * known[:, None]
        for i, top in ((7, 1), (8, 1), (9, 1.2), (12, 1)):
            following[:, i] = following[:, i].clamp(0, top)
        fill_direction(following)
        following[:, 10:12] = moves[:, :2]
        won = outcome[:, 2]
        reward = torch.where(won, 9.99, mean[:, -1].clamp(-1.01, 0.99))
        return len(obs), reward, following, (won | outcome[:, 3]).float()
