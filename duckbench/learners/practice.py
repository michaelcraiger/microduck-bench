"""Practice attempts in parallel processes, with the counting, saving and logging every learner shares."""

import json
import multiprocessing as mp
import time

import numpy as np
import torch

from duckbench.tasks import get_task

SAVE_AT = [0, 10, 30, 100, 300, 1000, 2000, 3000, 4000, 8000, 10000, 16000, 30000, 100000]
ENVS = 6  # simulators per process
RECENT = 100  # attempts averaged in the log


def _worker(pipe, task_name, first_seed):
    task = get_task(task_name)
    envs = [task.practice_env(first_seed + 100_000 * i) for i in range(ENVS)]
    pipe.send(np.stack([env.reset() for env in envs]))
    while True:
        moves, choices = pipe.recv()
        steps = [env.step(m, int(c)) for env, m, c in zip(envs, moves, choices)]
        seen, rewards, ended, infos = zip(*steps)
        following = [env.reset() if e else s for env, e, s in zip(envs, ended, seen)]
        pipe.send(
            (
                np.stack(seen),
                np.stack(following),
                np.array(rewards, np.float32),
                np.array(ended, np.float32),
                [info for info, e in zip(infos, ended) if e],
            )
        )


class Practice:
    def __init__(self, task, arm, seed, attempts, minutes, out, settings, workers):
        out.mkdir(parents=True, exist_ok=True)
        (out / "settings.json").write_text(json.dumps(dict(settings, arm=arm, seed=seed), indent=1))
        self.out, self.minutes, self.began = out, minutes, time.time()
        self.log = open(out / "log.jsonl", "w")
        self.attempts = self.steps = 0
        self.recent = []
        self.save_at = [n for n in SAVE_AT if n <= attempts]
        torch.manual_seed(seed)
        torch.set_num_threads(1)
        context = mp.get_context("spawn")
        self.pipes, self.processes = [], []
        for w in range(workers):
            ours, theirs = context.Pipe()
            first_seed = 1_000_000_000 + 10_000_000 * seed + 1_000_000 * w  # far from every held-out start
            process = context.Process(target=_worker, args=(theirs, task.name, first_seed), daemon=True)
            process.start()
            theirs.close()
            self.pipes.append(ours)
            self.processes.append(process)
        self.obs = torch.from_numpy(np.concatenate([pipe.recv() for pipe in self.pipes]))

    @property
    def elapsed(self):
        return (time.time() - self.began) / 60

    def send(self, moves, choices):
        """Returns at once, so the learner can update while the simulators run."""
        for pipe, m, c in zip(self.pipes, moves.split(ENVS), choices.split(ENVS)):
            pipe.send((m.numpy(), c.numpy()))

    def receive(self, extra=None):
        """(features after the step, reward, ended). `self.obs` moves on to the next attempt where one ended."""
        got = [pipe.recv() for pipe in self.pipes]
        seen, self.obs, rewards, ended = (torch.from_numpy(np.concatenate(part)) for part in list(zip(*got))[:4])
        infos = [info for part in got for info in part[4]]
        before = self.attempts
        self.attempts += len(infos)
        self.steps += len(seen)
        self.recent = (self.recent + infos)[-RECENT:]
        every = 25 if self.attempts < 3000 else 250
        if before // every != self.attempts // every:
            rates = {k: round(sum(bool(i[k]) for i in self.recent) / len(self.recent), 2) for k in self.recent[0]}
            row = dict(min=round(self.elapsed, 2), episodes=self.attempts, steps=self.steps, **rates, **(extra or {}))
            self.log.write(json.dumps(row) + "\n")
            self.log.flush()
        return seen, rewards, ended

    def finished(self, policy):
        """Save the policy when due. True once the attempts or the time run out."""
        while self.save_at and self.attempts >= self.save_at[0]:
            policy.save(self.out / f"ep{self.save_at.pop(0):06d}.pt")
        out_of_time = self.elapsed > self.minutes
        if self.save_at and out_of_time:
            policy.save(self.out / f"final_ep{self.attempts:06d}.pt")
        if self.save_at and not out_of_time:
            return False
        for process in self.processes:
            process.terminate()
        return True
