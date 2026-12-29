"""A backflip off a platform."""

import math
from functools import cache
from pathlib import Path

import mujoco

from duckbench.tasks.base import Frame, Metric, Task, percent
from duckbench.tasks.flip import sim as flip
from duckbench.tasks.flip.learning import INTERFACE, FlipPractice, FlipWorld
from duckbench.tasks.flip.stress import CHANGES, StressedFlipSim, random_change

PLATFORM_M = 0.8


def number(value):
    return "-" if value is None else value if isinstance(value, str) else f"{value:.2f}"


def trace_table(trace):
    """Every 40 ms through the flip, every 0.4 s after it."""
    lines = ["t rot rate accel | x z(trunk) contact | measured hip knee ankle neck head | commanded hip knee ankle neck head"]
    for i, (obs, action, x, z, contact) in enumerate(trace):
        if (i % 2 == 0 and obs["time_s"] < 1.6) or i % 20 == 0:
            measured = " ".join(number(obs[j]) for j in flip.JOINTS)
            commanded = "BALANCE" if action.get("balance") else " ".join(number(action.get(j)) for j in flip.JOINTS)
            lines.append(
                f"{obs['time_s']:.2f} {obs['rotation_deg']:.0f} {obs['rate_dps']:.0f} {obs['accel_g']:.1f} | "
                f"{x:.2f} {z:.2f} {contact} | {measured} | {commanded}"
            )
    return "\n".join(lines)


class FlipTask(Task):
    name = "flip"
    title = "Backflip off an 80 cm platform"
    eval_seeds = range(20_000, 20_090)
    practice_seed = 700_000
    interface = INTERFACE
    metrics = [
        Metric("Lands the backflip", "% of unseen starts", percent("success")),
        Metric("Lands it cleanly: only the feet touch the mat", "% of unseen starts", percent("clean")),
    ]
    learner_settings = {
        "ppo": dict(learning_rate=1e-3, entropy=0.01, log_std=-0.7),
        "sac": dict(log_std=-0.7, memory=300_000),
        "sac-model": dict(log_std=-0.7, memory=300_000, updates_per_step=1),
    }
    changes = CHANGES
    film_fps, film_size = 40, (640, 440)
    history_outro = "Work out from the numbers what went wrong and write an improved complete version."

    def make_sim(self):
        return flip.FlipSim(PLATFORM_M)

    def episode(self, sim, seed, act, trace=None, repeat=0):
        return flip.episode(sim, seed, act, trace)  # a repeat differs only in the controller's own noise

    def practice_env(self, first_seed):
        return FlipPractice(first_seed, PLATFORM_M)

    def make_world_model(self, members):
        return FlipWorld(members)

    def prompt(self):
        torque = float(self.make_sim().model.actuator_forcerange[:, 1].max())
        return (Path(__file__).parent / "prompt.txt").read_text() % dict(
            h=PLATFORM_M, tf=(2 * PLATFORM_M / 9.81) ** 0.5, tq=torque
        )

    def feedback(self, results, traces):
        """Summaries first and one full trace last, so older versions keep every summary."""
        first, *others = [f"attempt {i}: {result}" for i, result in enumerate(results, 1)]
        return "\n".join([*others, f"{first}\nTRACE\n{trace_table(traces[0])}"])

    def random_change(self, seed, scale):
        return random_change(seed, scale)

    @cache
    def _stressed(self, height):
        return StressedFlipSim(height)

    def stressed_episode(self, change, seed, act):
        sim = self._stressed(PLATFORM_M + round(change.get("height", 0.0), 2))
        sim.change = change
        return flip.episode(sim, seed, act)

    def outcome(self, result):
        if not result["success"]:
            return "FAILED"
        return "LANDED, FEET ONLY" if result["clean"] else "LANDED, BUT MORE THAN FEET TOUCHED"

    def film(self, sim, seed, act):
        """The flight at 200 frames a second, so it plays 5x slower than the rest."""
        width, height = self.film_size
        renderer, camera, frames, steps = mujoco.Renderer(sim.model, height=height, width=width), mujoco.MjvCamera(), [], 0
        camera.lookat[:] = -0.15, 0, sim.height * 0.55
        camera.distance, camera.azimuth, camera.elevation = 1.35 + 0.5 * sim.height, 90, -8

        def grab(sim):
            nonlocal steps
            steps += 1
            seconds = steps * sim.model.opt.timestep
            flight = 0.1 < seconds < 1.6
            if seconds < 4.2 and steps % (1 if flight else 5) == 0:
                renderer.update_scene(sim.data, camera)
                frames.append(
                    Frame(
                        renderer.render().copy(),
                        f"turned {abs(math.degrees(sim.rotation)):.0f}°",
                        "flight 5x slower" if flight else "real speed",
                    )
                )

        sim.on_physics_step = grab
        try:
            result = flip.episode(sim, seed, act)
        finally:
            sim.on_physics_step = None
            renderer.close()
        last = frames[-1]
        return frames + [Frame(last.image, last.caption, last.speed, done=True)] * self.film_fps, result
