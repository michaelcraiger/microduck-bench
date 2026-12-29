"""An ensemble that learns what happens one decision later. Tasks subclass it with what they know about their features."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class EnsembleLinear(nn.Module):
    def __init__(self, members, n_in, n_out):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(members, n_in, n_out) / math.sqrt(n_in))
        self.bias = nn.Parameter(torch.zeros(members, 1, n_out))

    def forward(self, x):
        return torch.baddbmm(self.bias, x, self.weight)


class WorldModel(nn.Module):
    """Predicts the change of some features (`predicted`) and the reward as Gaussians, plus some yes/no outcomes."""

    predicted: list
    log_std_limits = (-4, 2)

    def __init__(self, members, n_in, n_outcomes, hidden=200):
        super().__init__()
        self.members, self.n_targets = members, len(self.predicted) + 1
        self.layers = nn.ModuleList(
            [
                EnsembleLinear(members, n_in, hidden),
                EnsembleLinear(members, hidden, hidden),
                EnsembleLinear(members, hidden, 2 * self.n_targets + n_outcomes),
            ]
        )
        self.register_buffer("scale", torch.ones(self.n_targets))

    # ---- what a task fills in ----
    def encode_choice(self, choice):
        raise NotImplementedError

    def loss(self, obs, moves, choice, reward, following, ended):
        raise NotImplementedError

    def imagine(self, obs, moves, choice):
        """(rows used, reward, next features, ended)"""
        raise NotImplementedError

    # ---- shared ----
    def forward(self, obs, moves, choice):
        x = torch.cat([obs, moves, self.encode_choice(choice)], -1)
        for layer in self.layers[:-1]:
            x = F.silu(layer(x))
        out, n = self.layers[-1](x), self.n_targets
        return out[..., :n], out[..., n : 2 * n].clamp(*self.log_std_limits), out[..., 2 * n :]

    def targets(self, obs, following, reward):
        return torch.cat([(following - obs)[..., self.predicted], reward[..., None]], -1)

    def fit_scale(self, data):
        obs, _, _, reward, following, _ = data
        self.scale.copy_(self.targets(obs, following, reward).std(0).clamp(min=1e-2))

    def gaussian_loss(self, mean, log_std, obs, following, reward):
        error = (self.targets(obs, following, reward) / self.scale - mean) / log_std.exp()
        return 0.5 * error**2 + log_std

    def sample(self, obs, moves, choice):
        """Each row is predicted by one member. Returns the usable rows of the inputs, then
        (mean, sampled change and reward, sampled outcomes)."""
        rows = len(obs) // self.members * self.members
        obs, moves, choice = obs[:rows], moves[:rows], choice[:rows]
        split = [x.reshape(self.members, -1, *x.shape[1:]) for x in (obs, moves, choice)]
        mean, log_std, logits = (x.flatten(0, 1) for x in self(*split))
        change = (mean + log_std.exp() * torch.randn_like(mean)) * self.scale
        return (obs, moves), mean * self.scale, change, torch.rand_like(logits) < logits.sigmoid()
