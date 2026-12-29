"""The policy every learner trains: Gaussian moves squashed by tanh, plus one discrete choice."""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FIRST_CHOICE_BIAS = 2.5  # the first choice is "nothing special", so exploration rarely triggers the others


def tanh_net(n_in, n_out, hidden=128):
    return nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, n_out))


def norm_net(n_in, n_out, hidden=256):
    return nn.Sequential(
        nn.Linear(n_in, hidden),
        nn.LayerNorm(hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden),
        nn.LayerNorm(hidden),
        nn.ReLU(),
        nn.Linear(hidden, n_out),
    )


class Policy(nn.Module):
    """`fixed_std` (PPO): one learned spread for all states. Otherwise (SAC) the spread depends on the state."""

    def __init__(self, n_obs, n_moves, n_choices, fixed_std, log_std):
        super().__init__()
        self.shape = dict(n_obs=n_obs, n_moves=n_moves, n_choices=n_choices, fixed_std=fixed_std, log_std=log_std)
        self.n_moves, self.fixed_std, self.start_log_std = n_moves, fixed_std, log_std
        if fixed_std:
            self.net = tanh_net(n_obs, n_moves + n_choices)
            self.log_std = nn.Parameter(torch.full((n_moves,), log_std))
        else:
            self.net = norm_net(n_obs, 2 * n_moves + n_choices)
        with torch.no_grad():
            self.net[-1].weight.mul_(0.01)
            self.net[-1].bias.zero_()
            self.net[-1].bias[-n_choices] = FIRST_CHOICE_BIAS

    def distribution(self, obs):
        """(mean, log std, log probability of each choice)"""
        out, n = self.net(obs), self.n_moves
        if self.fixed_std:
            return out[..., :n], self.log_std.expand(*out.shape[:-1], n), out[..., n:].log_softmax(-1)
        return out[..., :n], (out[..., n : 2 * n] + self.start_log_std).clamp(-5, 1), out[..., 2 * n :].log_softmax(-1)

    def forward(self, obs, generator=None):
        """(sampled moves before tanh, their log density after tanh, log probability of each choice)"""
        mean, log_std, log_choice = self.distribution(obs)
        noise = torch.randn(mean.shape, generator=generator)
        moves = mean + log_std.exp() * noise
        squash = 2 * (math.log(2) - moves - F.softplus(-2 * moves))
        return moves, (-0.5 * noise**2 - log_std - 0.5 * math.log(2 * math.pi) - squash).sum(-1), log_choice

    def log_prob(self, obs, moves, choice):
        """(log probability of an action, entropy), both before tanh, as PPO needs."""
        mean, log_std, log_choice = self.distribution(obs)
        normal = torch.distributions.Normal(mean, log_std.exp())
        log_prob = normal.log_prob(moves).sum(-1) + log_choice.gather(-1, choice[..., None])[..., 0]
        return log_prob, normal.entropy().sum(-1) - (log_choice.exp() * log_choice).sum(-1)

    def save(self, path):
        torch.save(dict(shape=self.shape, weights=self.state_dict()), path)


def load_policy(path, interface, seed=0):
    """As `act(obs, memory)`. It samples, exactly as in training: the single most likely choice is
    "nothing special" even when the policy has learned to do more, so always taking it would never kick."""
    saved = torch.load(path)
    policy = Policy(**saved["shape"])
    policy.load_state_dict(saved["weights"])
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(seed)

    def act(obs, memory):
        calls = memory["calls"] = memory.get("calls", -1) + 1
        if calls % interface.hold == 0:
            last = memory.get("last", np.zeros(interface.n_moves))
            with torch.no_grad():
                moves, _, log_choice = policy(torch.from_numpy(interface.features(obs, last)), generator)
            choice = int(torch.multinomial(log_choice.exp(), 1, generator=generator))
            memory["last"] = np.tanh(moves.numpy())
            memory["action"] = interface.command(moves.numpy(), choice)
        return memory["action"]

    return act
