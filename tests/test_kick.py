import numpy as np

from duckbench.controllers import load_controller
from duckbench.results import Version


def test_doing_nothing_and_kicking_blindly_both_fail(kick):
    task, sim = kick
    idle = task.episode(sim, 3, lambda obs, memory: {})
    blind = task.episode(sim, 3, lambda obs, memory: dict(kick="right"))
    assert not idle["success"] and idle["kicks"] == 0
    assert not blind["success"] and blind["kicks"] > 0


def test_an_attempt_replays_exactly(kick):
    task, sim = kick
    act = load_controller(Version("kick", "claude-opus-5-6", 1, 15).path, task)
    first = task.episode(sim, 10_000, act)
    task.episode(sim, 10_001, act)
    assert first["success"] and task.episode(sim, 10_000, act) == first


def test_a_crashing_controller_only_fails(kick):
    task, sim = kick
    result = task.episode(sim, 3, lambda obs, memory: 1 / 0)
    assert not result["success"] and "ZeroDivisionError" in result["reason"]


def test_the_stand_in_camera_agrees_with_the_rendered_one(kick):
    _, sim = kick
    agree, gaps = [], []
    try:
        for seed in range(6):
            sim.camera = True
            sim.start(seed)
            for i in range(100):
                if i % 10 == 0:
                    sim.act(vx=0.2, wz=1.2 if seed % 2 else -1.2)
                sim.tick()
                if i % 10 == 9:
                    rendered, track = dict(sim._ball_seen), list(sim._ball_track)
                    sim._geometric_ball()
                    stand_in = dict(sim._ball_seen)
                    sim._ball_seen = rendered
                    sim._ball_track.clear()
                    sim._ball_track.extend(track)
                    agree.append(rendered["visible"] == stand_in["visible"])
                    if rendered["visible"] and stand_in["visible"]:
                        gaps.append(abs(rendered["est_forward_m"] - stand_in["est_forward_m"]))
    finally:
        sim.camera = True
    assert np.mean(agree) > 0.85 and len(gaps) > 5 and np.median(gaps) < 0.06
