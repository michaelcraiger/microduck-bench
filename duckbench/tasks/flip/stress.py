"""The backflip on a robot and platform that differ from the ones practised on."""

import mujoco
import numpy as np

from duckbench.tasks.flip.sim import HEEL_GAP, JOINTS, FlipSim

CHANGES = {
    "as trained": {},
    "10% lighter": dict(mass=0.9),
    "10% heavier": dict(mass=1.1),
    "20% heavier": dict(mass=1.2),
    "head 20% heavier": dict(head_mass=1.2),
    "battery 0.5 V lower": dict(volts=-0.5),
    "battery 1 V lower": dict(volts=-1.0),
    "grip 30% lower": dict(grip=0.7),
    "grip 50% lower": dict(grip=0.5),
    "motors 10 ms slower": dict(lag=2),
    "motors 20 ms slower": dict(lag=4),
    "tilt sensor 5 deg off": dict(tilt_deg=5.0),
    "tilt sensor -5 deg off": dict(tilt_deg=-5.0),
    "joint sensors 0.05 rad off": dict(joint_rad=0.05),
    "starts 2 cm from edge": dict(from_edge=0.02),
    "platform 5 cm lower": dict(height=-0.05),
    "platform 5 cm higher": dict(height=0.05),
}


def random_change(seed, scale):
    """scale=1: about what separate real robots might differ by (a guess). 2: double that."""
    rng = np.random.default_rng([seed, 77])
    spread = lambda s: float(rng.uniform(-s, s)) * scale
    return dict(
        mass=1 + spread(0.06),
        head_mass=1 + spread(0.08),
        volts=spread(0.4),
        grip=1 + spread(0.2),
        lag=int(round(scale * rng.uniform(-0.5, 1.5))),  # physics steps of 5 ms
        tilt_deg=spread(2.5),
        joint_rad=spread(0.025),
        from_edge=scale * float(rng.uniform(0, 0.006)),
        height=spread(0.015),
    )


class StressedFlipSim(FlipSim):
    change = {}

    def __init__(self, height):
        super().__init__(height)
        m = self.model
        self.original = m.body_mass.copy(), m.body_inertia.copy(), self.friction.copy()
        head = m.jnt_bodyid[m.joint("head_pitch").id]
        self.head_bodies = [b for b in range(m.nbody) if self._is_part_of(b, head)]

    def _is_part_of(self, body, ancestor):
        while body and body != ancestor:
            body = self.model.body_parentid[body]
        return body == ancestor

    def start(self, seed):
        model, change = self.model, self.change
        mass, inertia, friction = self.original
        scale = np.full(model.nbody, change.get("mass", 1.0))
        scale[self.head_bodies] *= change.get("head_mass", 1.0)
        model.body_mass[:] = mass * scale
        model.body_inertia[:] = inertia * scale[:, None]
        mujoco.mj_setConst(model, self.data)
        self.friction = friction * change.get("grip", 1.0)
        self.heel_gap, self.extra_lag = HEEL_GAP + change.get("from_edge", 0.0), change.get("lag", 0)
        super().start(seed)
        self.motors.model.actuator.vin += change.get("volts", 0.0)

    def observe(self):
        obs = super().observe()
        obs["rotation_deg"] += self.change.get("tilt_deg", 0.0)
        for joint in JOINTS:
            obs[joint] += self.change.get("joint_rad", 0.0)
        return obs
