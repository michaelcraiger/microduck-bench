import pytest

from duckbench.controllers import load_controller
from duckbench.results import Version, load_scores
from duckbench.tasks.flip.sim import END_S

STAND = dict(hip=-0.458, knee=-0.005, ankle=0.453, neck=0.349, head=0.349)


def test_staying_on_the_platform_fails(flip):
    task, sim = flip
    result = task.episode(sim, 1, lambda obs, memory: {"balance": True})
    assert not result["success"] and not result["left"]


@pytest.mark.parametrize("spin, lands", [(0, False), (-13.5, True), (-14.5, True), (-15, True), (-15.5, False), (-16, False)])
def test_thrown_with_a_known_spin(flip, spin, lands):
    _, sim = flip
    sim.start(3)
    d = sim.data
    d.qpos[0], d.qpos[2] = -0.4, d.qpos[2] + 0.02
    d.qvel[:] = 0
    d.qvel[0], d.qvel[4] = -0.2, spin
    landed = False
    while sim.time < END_S:
        landed = landed or sim.observe()["accel_g"] > 1.5
        sim.act({"balance": True} if landed else STAND)
        sim.step()
    assert sim.result()["success"] == lands


def test_a_stored_score_replays_exactly(flip):
    task, sim = flip
    version = Version("flip", "claude-opus-5-6", 1, 21)
    stored = load_scores("flip")[version][0]
    assert dict(task.episode(sim, stored["seed"], load_controller(version.path, task)), repeat=0) == stored


def test_practice_pays_for_a_flip(flip):
    """The learners' reward: a landed flip earns far more than standing still."""
    import numpy as np

    from duckbench.tasks.flip.learning import STAND as CENTRE
    from duckbench.tasks.flip.learning import FlipPractice

    task, _ = flip
    env = FlipPractice(1, 0.8)

    def play(act):
        env.reset()
        memory, total, ended = {}, 0, False
        while not ended:
            action = act(env.sim.observe(), memory)
            targets = np.array([CENTRE[i] if action.get(j) is None else action[j] for i, j in enumerate(STAND)])
            moves = np.arctanh(np.clip((targets - CENTRE) / 2.5, -0.999, 0.999))
            _, reward, ended, info = env.step(moves, bool(action.get("balance")))
            total += reward
        return total, info["success"]

    claude = load_controller(Version("flip", "claude-opus-5-6", 1, 21).path, task)
    flips = [play(claude) for _ in range(4)]
    assert any(success for _, success in flips)
    assert min(total for total, success in flips if success) > 10 > 2 > play(lambda obs, memory: {})[0]
