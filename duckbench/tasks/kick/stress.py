"""The kick on a robot and camera that differ from the ones practised on."""

import math

import mujoco
import numpy as np

from duckbench.tasks.kick.sim import KickSim, to_world

CHANGES = {
    "as trained": {},
    "20% heavier": dict(mass=1.2),
    "battery 1 V lower": dict(volts=-1.0),
    "grip 50% lower": dict(grip=0.5),
    "motors 20 ms slower": dict(lag=4),
    "ball reads 15% too far": dict(range_scale=1.15),
    "ball reads 15% too near": dict(range_scale=0.85),
    "ball direction 5 deg off": dict(bearing_deg=5.0),
    "camera misses 40% of looks": dict(missed=0.4),
}


def random_change(seed, scale):
    """scale=1: about what separate real robots might differ by (a guess). 2: double that."""
    rng = np.random.default_rng([seed, 78])
    spread = lambda s: float(rng.uniform(-s, s)) * scale
    return dict(
        mass=1 + spread(0.06),
        volts=spread(0.4),
        grip=1 + spread(0.2),
        lag=int(round(scale * rng.uniform(-0.5, 1.5))),  # physics steps of 5 ms
        range_scale=1 + spread(0.07),
        bearing_deg=spread(2.5),
        missed=scale * float(rng.uniform(0, 0.2)),
    )


class StressedKickSim(KickSim):
    change, original = {}, None

    def start(self, seed, repeat=0):
        model, change = self.model, self.change
        actuator, delay = self.bam_ctrl.model.actuator, self.policy.bam_delay
        if self.original is None:
            self.original = model.body_mass.copy(), model.body_inertia.copy(), model.geom_friction.copy(), actuator.vin
        mass, inertia, friction, volts = self.original
        scale = np.full(model.nbody, change.get("mass", 1.0))
        ball_joint = next(j for j in range(model.njnt) if model.jnt_qposadr[j] == self.policy.ball_qpos_adr)
        scale[model.jnt_bodyid[ball_joint]] = 1.0
        model.body_mass[:] = mass * scale
        model.body_inertia[:] = inertia * scale[:, None]
        model.geom_friction[:] = friction * change.get("grip", 1.0)
        mujoco.mj_setConst(model, self.data)
        actuator.vin = volts + change.get("volts", 0.0)
        delay.min_lag, delay.max_lag = 3 + change.get("lag", 0), 6 + change.get("lag", 0)
        self.misses = np.random.default_rng([seed, 79])
        super().start(seed, repeat)
        delay.history = [delay.command.copy()] * (delay.max_lag + 1)

    def _look(self):
        if self.change.get("missed") and self.misses.random() < self.change["missed"]:
            self._ball_seen = {**self._ball_seen, "visible": False}
        else:
            super()._look()

    def observe(self):
        obs = super().observe()
        if obs["ball_forward_m"] is not None:
            forward, left = to_world(obs["ball_forward_m"], obs["ball_left_m"], math.radians(self.change.get("bearing_deg", 0.0)))
            k = self.change.get("range_scale", 1.0)
            obs["ball_forward_m"], obs["ball_left_m"] = k * forward, k * left
        return obs
