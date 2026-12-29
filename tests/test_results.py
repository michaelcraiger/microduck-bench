import json

import pytest

from duckbench.controllers import load_code
from duckbench.results import Version, by_run, dollars, load_scores, shared_points, training_minutes
from duckbench.write import build_prompt, extract_code


def test_model_written_code_gets_only_math():
    assert load_code("import math\ndef act(obs, mem): return math.floor(2.5)")({}, {}) == 2
    for bad in ("import os", "from math import pi", "x = ().__class__", "__import__('os')"):
        with pytest.raises(ValueError):
            load_code(bad + "\ndef act(obs, mem): pass")
    with pytest.raises(NameError):
        load_code("def act(obs, mem): open('x')")({}, {})


def test_code_is_found_in_a_reply():
    assert extract_code("Here:\n```python\nx = 1\n```\nDone") == "x = 1\n"
    assert extract_code("x = 1") == "x = 1"


def test_older_versions_lose_their_traces():
    class Task:
        history_intro, history_outro = "Before:", "Improve."
        prompt = staticmethod(lambda: "Do it.")

    text = build_prompt(Task, [f"version {i}\nTRACE\nrow {i}" for i in range(3)])
    assert text == "Do it.\n\nBefore:\nversion 0\n\nversion 1\nTRACE\nrow 1\n\nversion 2\nTRACE\nrow 2\n\nImprove."


def test_runs_stopped_by_the_clock_share_one_last_point():
    def run(i, last):
        return {n: Version("kick", "ppo", i, n) for n in (0, 1000, 10000)} | {last: Version("kick", "ppo", i, last, True)}

    points = shared_points({1: run(1, 11000), 2: run(2, 12000)})
    assert [x for x, _ in points] == [0, 1000, 11500]  # 10,000 is dropped: it is nearly the end


def test_a_resumed_run_adds_up_its_sittings(tmp_path):
    log = tmp_path / "log.jsonl"
    log.write_text("\n".join(json.dumps(dict(min=m, episodes=e)) for m, e in ((1, 100), (2, 200), (1, 300))))
    assert training_minutes(log, 300) == 3
    assert training_minutes(log, 250) is None  # nothing logged near it


def test_published_results():
    """The README's tables."""

    def rate(task, arm, attempts, key="success"):
        scores = load_scores(task)
        versions = next(v for x, v in shared_points(by_run(scores)[arm]) if abs(x - attempts) < 0.1 * attempts)
        episodes = [[bool(e[key]) for e in scores[v]] for v in versions]
        return round(100 * sum(sum(e) / len(e) for e in episodes) / len(episodes))

    kick = {"claude-opus-5-6": (9, 100), "sac-model": (1000, 52), "sac": (1000, 38), "ppo": (11000, 74)}
    flip = {"claude-opus-5-6": (21, 92, 54), "sac-model": (1000, 35, 4), "sac": (1000, 42, 0), "ppo": (11000, 69, 6)}
    assert rate("kick", "ppo", 1000) == 33 and rate("flip", "ppo", 1000) == 2
    for arm, (attempts, success) in kick.items():
        assert rate("kick", arm, attempts) == success
    for arm, (attempts, success, clean) in flip.items():
        assert (rate("flip", arm, attempts), rate("flip", arm, attempts, "clean")) == (success, clean)


def test_cost_never_falls():
    for task in ("kick", "flip"):
        for runs in by_run(load_scores(task)).values():
            for run in runs.values():
                spent = [d for d in (dollars(run[n]) for n in sorted(run)) if d is not None]
                assert spent == sorted(spent)
