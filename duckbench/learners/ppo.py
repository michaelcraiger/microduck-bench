"""PPO: model-free, learns only from the latest practice."""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from duckbench.learners.policy import Policy, tanh_net


@dataclass
class Settings:
    workers: int = 4
    rollout: int = 128  # decisions per simulator between updates
    epochs: int = 8
    batch: int = 512
    learning_rate: float = 3e-4
    discount: float = 0.99
    trace: float = 0.95
    clip: float = 0.2
    entropy: float = 0.003
    log_std: float = -0.5  # spread of the moves at the start


def advantages(rewards, values, ended, last_value, discount, trace):
    out, running = torch.zeros_like(rewards), 0
    for t in reversed(range(len(rewards))):
        going = 1 - ended[t]
        running = rewards[t] + discount * last_value * going - values[t] + discount * trace * going * running
        out[t], last_value = running, values[t]
    return out


def train(practice, interface, s):
    policy = Policy(interface.n_obs, interface.n_moves, interface.n_choices, fixed_std=True, log_std=s.log_std)
    critic = tanh_net(interface.n_obs, 1)
    parameters = [*policy.parameters(), *critic.parameters()]
    optimiser = torch.optim.Adam(parameters, s.learning_rate, eps=1e-5)
    while not practice.finished(policy):
        steps = []
        for _ in range(s.rollout):
            obs = practice.obs
            with torch.no_grad():
                moves, _, log_choice = policy(obs)
                choice = torch.multinomial(log_choice.exp(), 1)[:, 0]
                log_prob, _ = policy.log_prob(obs, moves, choice)
                value = critic(obs)[:, 0]
            practice.send(moves, choice)
            _, reward, ended = practice.receive()
            steps.append((obs, moves, choice, log_prob, value, reward, ended))
        obs, moves, choice, old_log_prob, value, reward, ended = (torch.stack(x) for x in zip(*steps))
        with torch.no_grad():
            last_value = critic(practice.obs)[:, 0]
        advantage = advantages(reward, value, ended, last_value, s.discount, s.trace)
        target = advantage + value
        obs, moves, choice, old_log_prob, advantage, target = (
            x.flatten(0, 1) for x in (obs, moves, choice, old_log_prob, advantage, target)
        )
        for _ in range(s.epochs):
            for i in torch.randperm(len(obs)).split(s.batch):
                log_prob, entropy = policy.log_prob(obs[i], moves[i], choice[i])
                ratio = (log_prob - old_log_prob[i]).exp()
                a = (advantage[i] - advantage[i].mean()) / (advantage[i].std() + 1e-8)
                policy_loss = -torch.min(ratio * a, ratio.clamp(1 - s.clip, 1 + s.clip) * a).mean()
                value_loss = F.mse_loss(critic(obs[i])[:, 0], target[i])
                loss = policy_loss + 0.5 * value_loss - s.entropy * entropy.mean()
                optimiser.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(parameters, 0.5)
                optimiser.step()
