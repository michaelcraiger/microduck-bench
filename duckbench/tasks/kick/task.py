"""Find the ball and kick it."""

from functools import cached_property
from pathlib import Path

import mujoco
import numpy as np

from duckbench.tasks.base import Frame, Metric, Task, percent
from duckbench.tasks.kick import sim as kick
from duckbench.tasks.kick.learning import INTERFACE, KickPractice, KickWorld
from duckbench.tasks.kick.stress import CHANGES, StressedKickSim, random_change


def median_seconds(episodes):
    seconds = sorted(e["sim_s"] for e in episodes if e["success"])
    return seconds[len(seconds) // 2] if len(seconds) >= 3 else None


def accuracy(episodes):
    kicks = sum(e.get("kicks", 0) for e in episodes)
    return 100 * sum(e["success"] for e in episodes) / kicks if kicks >= 10 else None


def number(value):
    return "-" if value is None else f"{value:.2f}"


def trace_table(trace, rows=45):
    """About `rows` evenly spaced decisions, plus every one that asked for a kick."""
    lines = ["t visible fwd left age yaw | vx wz head kick"]
    spacing = max(1, len(trace) // rows)
    for obs, action in [step for i, step in enumerate(trace) if i % spacing == 0 or step[1].get("kick")][:80]:
        lines.append(
            f"{obs['time_s']:.1f} {int(obs['ball_visible'])} {number(obs['ball_forward_m'])} {number(obs['ball_left_m'])} "
            f"{number(obs['ball_age_s'])} {obs['yaw_rad']:.2f} | {number(action.get('vx'))} {number(action.get('wz'))} "
            f"{number(action.get('head_down'))} {action.get('kick') or '-'}"
        )
    return "\n".join(lines)


class KickTask(Task):
    name = "kick"
    title = "Find the ball and kick it"
    eval_seeds = range(10_000, 10_030)
    practice_seed = 500_000
    interface = INTERFACE
    metrics = [
        Metric("Kicks the ball", "% of unseen starts", percent("success")),
        Metric("Time to a successful kick", "median seconds, successes only", median_seconds, (0, 62)),
        Metric("Kick accuracy", "successes per 100 kicks tried", accuracy),
    ]
    learner_settings = {
        "ppo": dict(rollout=64, batch=256, entropy=0.005),
        "sac": dict(choice_entropy=0.25),
        "sac-model": dict(choice_entropy=0.25),
    }
    changes = CHANGES
    film_fps, film_size = 25, (640, 384)
    history_intro = "Your previous versions and what happened in practice (each row of a trace is one decision):"

    def make_sim(self):
        return kick.KickSim(camera=True)

    def episode(self, sim, seed, act, trace=None, repeat=0):
        return kick.episode(sim, seed, act, trace, repeat)

    def practice_env(self, first_seed):
        return KickPractice(first_seed)

    def make_world_model(self, members):
        return KickWorld(members)

    def prompt(self):
        return (Path(__file__).parent / "prompt.txt").read_text()

    def feedback(self, results, traces):
        return "\n".join(
            f"attempt {i}: success={r['success']} ({r['reason']}), kicks tried {r['kicks']}, best kicked distance {r['best_kick_m']} m, "
            f"{r['sim_s']} s\nTRACE\n{trace_table(trace)}"
            if "kicks" in r
            else f"attempt {i}: {r}"
            for i, (r, trace) in enumerate(zip(results, traces), 1)
        )

    def random_change(self, seed, scale):
        return random_change(seed, scale)

    @cached_property
    def _stressed(self):
        return StressedKickSim(camera=True)

    def stressed_episode(self, change, seed, act):
        self._stressed.change = change
        return kick.episode(self._stressed, seed, act)

    def outcome(self, result):
        return f"{'KICKED IT' if result['success'] else result['reason'].upper()}  {result['sim_s']:.0f} s"

    def film(self, sim, seed, act, speed=4):
        width, height = self.film_size
        renderer, camera, frames, ticks = mujoco.Renderer(sim.model, height=height, width=width), mujoco.MjvCamera(), [], 0
        camera.distance, camera.elevation, camera.azimuth = 1.35, -38, 90
        look = None

        def grab(sim):
            nonlocal look, ticks
            middle = (np.array(sim.pose()[:2]) + sim.ball()[:2]) / 2
            look = middle if look is None else look + 0.02 * (middle - look)
            if ticks % (2 * speed) == 0:  # 50 ticks a second, 25 frames a second
                camera.lookat[:] = *look, 0.06
                renderer.update_scene(sim.data, camera)
                done = sim.score["done"]
                frames.append(Frame(renderer.render().copy(), f"{sim.sim_time:.0f} s", f"{speed}x speed", done))
            ticks += 1

        result = kick.episode(sim, seed, act, on_tick=grab)
        with kick.quiet():
            for _ in range(60):  # let the ball roll on
                sim.tick()
                grab(sim)
        renderer.close()
        return frames, result
