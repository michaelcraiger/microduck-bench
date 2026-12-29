"""Runs on disk, their scores and their cost.

runs/<task>/<arm>/<run>/ep000015.py   a version, named by the practice attempts used so far (.pt for networks)
runs/<task>/<arm>/<run>/log.json(l)   cost or training time as practice went on
runs/<task>/scores.jsonl              one line per scored version, with every attempt
"""

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from duckbench.paths import RUNS

PRACTICE_PER_ROUND = 3  # attempts Claude watches between versions
DOLLARS_PER_KWH = 0.30  # assumed
WATTS = {"ppo": 25, "sac-model": 34, "sac": 26}  # one run alone on an M5 Pro: idle share plus its extra draw


@dataclass(frozen=True, order=True)
class Version:
    task: str
    arm: str
    run: int
    attempts: int
    final: bool = False  # stopped by the clock, not at a round number of attempts

    @property
    def folder(self):
        return RUNS / self.task / self.arm / str(self.run)

    @property
    def path(self):
        stem = f"{'final_' if self.final else ''}ep{self.attempts:06d}"
        return next((p for p in self.folder.glob(stem + ".*")), self.folder / (stem + ".pt"))


def saved_versions(task):
    """Every version on disk."""
    out = []
    for path in sorted((RUNS / task).glob("*/*/*ep*.*")):
        match = re.fullmatch(r"(final_)?ep(\d+)\.(py|pt)", path.name)
        if match:
            out.append(Version(task, path.parts[-3], int(path.parts[-2]), int(match[2]), bool(match[1])))
    return out


def scores_file(task):
    return RUNS / task / "scores.jsonl"


def load_scores(task):
    """{Version: [episode result, ...]}"""
    scores = {}
    if scores_file(task).exists():
        for line in scores_file(task).read_text().splitlines():
            row = json.loads(line)
            scores[Version(task, row["arm"], row["run"], row["attempts"], row["final"])] = row["episodes"]
    return scores


def append_score(version, episodes):
    row = dict(arm=version.arm, run=version.run, attempts=version.attempts, final=version.final, episodes=episodes)
    with open(scores_file(version.task), "a") as f:
        f.write(json.dumps(row) + "\n")


def by_run(scores):
    """{arm: {run: {attempts: Version}}}"""
    out = defaultdict(lambda: defaultdict(dict))
    for version in sorted(scores):
        out[version.arm][version.run][version.attempts] = version
    return out


def shared_points(runs):
    """Points on a learning curve that every run reached: [(attempts, [version of each run])].

    Runs stopped by the clock end at slightly different counts; their last versions form one point at the mean.
    """
    common = sorted(set.intersection(*[{a for a, v in run.items() if not v.final} for run in runs.values()]))
    points = [(a, [run[a] for run in runs.values()]) for a in common]
    last = [run[max(run)] for run in runs.values()]
    if all(v.final for v in last):
        end = sum(v.attempts for v in last) / len(last)
        points = [p for p in points if p[0] < 0.8 * end] + [(end, last)]  # not two points for the same moment
    return points


def training_minutes(log, attempts):
    """Training time when `attempts` was reached, or None if the log has no line near it.
    A resumed run restarts its clock, so add up the sittings."""
    earlier = previous = 0.0
    gap, minutes = float("inf"), None
    for line in Path(log).read_text().splitlines():
        row = json.loads(line)
        if row["min"] < previous:
            earlier += previous
        previous = row["min"]
        if abs(row["episodes"] - attempts) < gap:
            gap, minutes = abs(row["episodes"] - attempts), earlier + row["min"]
    return minutes if gap <= 0.1 * attempts else None


def dollars(version):
    """API list price of the tokens, or electricity for a learner. None if it was not logged."""
    if (version.folder / "log.json").exists():
        rounds = json.loads((version.folder / "log.json").read_text())
        return sum(r["cost_usd"] for r in rounds if r["round"] * PRACTICE_PER_ROUND <= version.attempts)
    if (version.folder / "log.jsonl").exists():
        minutes = training_minutes(version.folder / "log.jsonl", version.attempts)
        watts = next(w for algorithm, w in WATTS.items() if version.arm.startswith(algorithm))
        return None if minutes is None else minutes / 60 * watts / 1000 * DOLLARS_PER_KWH
    return None
