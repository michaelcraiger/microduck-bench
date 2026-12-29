"""Soft actor-critic: model-free, reuses old practice. Optionally adds one-step practice imagined by a learned
world model (MBPO style). With `world_model` off it is the identical learner, which is what makes the comparison fair."""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from duckbench.learners.policy import Policy, norm_net
from duckbench.learners.practice import ENVS


@dataclass
class Settings:
    workers: int = 1
    updates_per_step: int = 4
    batch: int = 256
    learning_rate: float = 3e-4
    discount: float = 0.99
    target_rate: float = 0.005  # how fast the slow copy of the critics follows
    warmup: int = 1500  # steps before learning starts
    choice_entropy: float = 0.1
    log_std: float = 0.0
    memory: int = 400_000
    # the world model's own
    world_model: bool = False
    members: int = 5
    real_share: float = 0.5  # of each batch
    imagine_every: int = 250  # steps
    imagine_from: int = 2000  # states
    imagine_keep: int = 20  # rounds of imagination kept


class Memory:
    def __init__(self, size, n_obs, n_moves):
        self.data = [
            torch.zeros(size, n_obs),
            torch.zeros(size, n_moves),
            torch.zeros(size, dtype=torch.long),
            torch.zeros(size),
            torch.zeros(size, n_obs),
            torch.zeros(size),
        ]
        self.size, self.filled, self.next = size, 0, 0

    def add(self, *rows):
        at = (self.next + torch.arange(len(rows[0]))) % self.size
        for column, row in zip(self.data, rows):
            column[at] = row
        self.next = (self.next + len(at)) % self.size
        self.filled = min(self.size, self.filled + len(at))

    def sample(self, n):
        at = torch.randint(self.filled, (n,))
        return [column[at] for column in self.data]

    def all(self):
        return [column[: self.filled] for column in self.data]


class SAC:
    def __init__(self, interface, s, world):
        n_obs, n_moves, n_choices = interface.n_obs, interface.n_moves, interface.n_choices
        critics = lambda: nn.ModuleList([norm_net(n_obs + n_moves, n_choices) for _ in range(2)])
        self.s, self.n_moves = s, n_moves
        self.policy = Policy(n_obs, n_moves, n_choices, fixed_std=False, log_std=s.log_std)
        self.critics, self.slow_critics = critics(), critics()
        self.slow_critics.load_state_dict(self.critics.state_dict())
        self.log_temperature = torch.tensor([math.log(0.1)] * 2, requires_grad=True)  # moves, choice
        self.policy_opt, self.critic_opt, self.temperature_opt = (
            torch.optim.Adam(p, s.learning_rate)
            for p in (self.policy.parameters(), self.critics.parameters(), [self.log_temperature])
        )
        self.real = Memory(s.memory, n_obs, n_moves)
        self.imagined = Memory(s.imagine_from * s.imagine_keep, n_obs, n_moves)
        self.world = world() if s.world_model else None
        if self.world:
            self.world_opt = torch.optim.AdamW(self.world.parameters(), 1e-3, weight_decay=1e-5)
        self.world_scaled = False
        self.updates = self.imagined_steps = 0

    def act(self, obs):
        with torch.no_grad():
            moves, _, log_choice = self.policy(obs)
            return moves, torch.multinomial(log_choice.exp(), 1)[:, 0]

    @staticmethod
    def worst_value(critics, obs, moves):
        return torch.stack([critic(torch.cat([obs, moves], -1)) for critic in critics]).amin(0)

    def learn_world(self, steps):
        s = self.s
        if not self.world_scaled:
            self.world.fit_scale(self.real.all())
            self.world_scaled = True
        for _ in range(ENVS):
            batch = [torch.stack(x) for x in zip(*[self.real.sample(s.batch) for _ in range(s.members)])]
            self.world_opt.zero_grad()
            self.world.loss(*batch).backward()
            self.world_opt.step()
        if steps // s.imagine_every != (steps - ENVS) // s.imagine_every and steps > 2 * s.warmup:
            obs = self.real.sample(s.imagine_from)[0]
            moves, choice = self.act(obs)
            rows, reward, following, ended = self.world.imagine(obs, moves.tanh(), choice)
            self.imagined.add(obs[:rows], moves[:rows].tanh(), choice[:rows], reward, following, ended)
            self.imagined_steps += rows

    def batch(self):
        s = self.s
        if self.imagined.filled == 0:
            return self.real.sample(s.batch)
        real = int(s.real_share * s.batch)
        return [torch.cat(x) for x in zip(self.real.sample(real), self.imagined.sample(s.batch - real))]

    def update(self):
        s = self.s
        obs, moves, choice, reward, following, ended = self.batch()
        heat_moves, heat_choice = self.log_temperature.exp().detach()

        def soft_value(critics, obs):
            new, log_prob, log_choice = self.policy(obs)
            value = self.worst_value(critics, obs, new.tanh()) - heat_choice * log_choice
            return (log_choice.exp() * value).sum(-1) - heat_moves * log_prob, log_prob, log_choice

        with torch.no_grad():
            target = reward + s.discount * (1 - ended) * soft_value(self.slow_critics, following)[0]
        x = torch.cat([obs, moves], -1)
        critic_loss = sum(F.mse_loss(c(x).gather(-1, choice[:, None])[:, 0], target) for c in self.critics)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        if self.updates % 2 == 0:
            self.critics.requires_grad_(False)
            value, log_prob, log_choice = soft_value(self.critics, obs)
            self.policy_opt.zero_grad()
            (-value).mean().backward()
            self.policy_opt.step()
            self.critics.requires_grad_(True)

            entropy = -(log_choice.exp() * log_choice).sum(-1).mean().detach()
            heat = self.log_temperature.exp()
            self.temperature_opt.zero_grad()
            (heat[0] * (self.n_moves - log_prob.mean().detach()) + heat[1] * (entropy - s.choice_entropy)).backward()
            self.temperature_opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(self.slow_critics.parameters()), list(self.critics.parameters()), s.target_rate)
        self.updates += 1


def train(practice, interface, s, world):
    learner = SAC(interface, s, world)
    while not practice.finished(learner.policy):
        obs = practice.obs
        moves, choice = learner.act(obs)
        practice.send(moves, choice)  # the simulators work while we learn
        if learner.real.filled >= s.warmup:
            if learner.world:
                learner.learn_world(practice.steps)
            for _ in range(s.updates_per_step * ENVS):
                learner.update()
        seen, reward, ended = practice.receive(dict(updates=learner.updates, imagined=learner.imagined_steps))
        learner.real.add(obs, moves.tanh(), choice, reward, seen, ended)
