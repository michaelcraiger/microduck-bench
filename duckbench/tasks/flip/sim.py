"""Backflip: the duck stands on a platform with its back to the drop, over a gym mat.

Real servo model (metal/plastic XL330 mix, battery sag, 15-30 ms command delay). A controller gets only what the
robot senses; the scorer reads the simulator. Success = left the platform, went upside down touching nothing, first
touched the mat with a foot, and ended standing on its feet only for the last second.
"""

import contextlib
import io
import math
import os

import infer_policy as ip
import mujoco
import numpy as np

from duckbench.paths import MICRODUCK_RL, POLICIES, REPO

JOINTS = {
    "hip": [("left_hip_pitch", 1), ("right_hip_pitch", -1)],
    "knee": [("left_knee", 1), ("right_knee", -1)],
    "ankle": [("left_ankle", 1), ("right_ankle", -1)],
    "neck": [("neck_pitch", 1)],
    "head": [("head_pitch", 1)],
}
CONTROL_DT, PHYSICS_STEPS, END_S = 0.02, 4, 5.0
SETTLE_S = 0.4
HEEL_GAP = 0.01  # m from the edge

ROBOT = MICRODUCK_RL / "src/mjlab_microduck/robot/microduck"
MODEL_DIR = REPO / "flip_model"  # links to the robot's files, plus the scenes written here
SCENE = """<mujoco model="flip"><include file="robot_allcollisions.xml"/>
<visual><headlight diffuse=".6 .6 .6" ambient=".35 .35 .35" specular="0 0 0"/><global offwidth="1280" offheight="960"/></visual>
<asset><texture type="skybox" builtin="gradient" rgb1=".3 .5 .7" rgb2="0 0 0" width="512" height="3072"/>
<texture type="2d" name="g" builtin="checker" mark="edge" rgb1=".2 .3 .4" rgb2=".1 .2 .3" markrgb=".8 .8 .8" width="300" height="300"/>
<material name="g" texture="g" texuniform="true" texrepeat="5 5"/></asset>
<worldbody><light pos="0 0 3.5" dir="0 0 -1" directional="true"/>
<geom name="floor" type="plane" size="0 0 .05" pos="0 0 -.1" material="g"/>
<geom name="mat" type="box" size="1.2 .6 .05" pos="-.6 0 -.05" rgba=".85 .35 .3 1" priority="1" friction="1 .005 .0001" solref=".02 1" solimp=".6 .95 .03"/>
<geom name="platform" type="box" size=".25 .25 {half:g}" pos="0.25 0 {half:g}" rgba=".75 .6 .4 1"/></worldbody>
<keyframe><key name="STAND" qpos="0 0 .12 1 0 0 0  0 -.087266 -.457924 -.00494 .452984  .349066 .349066 0 0 0  0 .087266 .457924 .00494 -.452984"/></keyframe></mujoco>"""


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


def scene_file(height):
    """Many processes start at once, so nothing may ever be half-written."""
    MODEL_DIR.mkdir(exist_ok=True)
    for source in ROBOT.iterdir():
        with contextlib.suppress(FileExistsError):
            (MODEL_DIR / source.name).symlink_to(source)
    path, text = MODEL_DIR / f"_scene_{height:g}.xml", SCENE.format(half=height / 2)
    if not path.exists() or path.read_text() != text:
        temporary = path.with_name(f"{path.stem}_{os.getpid()}.tmp")
        temporary.write_text(text)
        temporary.replace(path)
    return path


class FlipSim:
    heel_gap, extra_lag = HEEL_GAP, 0  # extra_lag: physics steps of 5 ms; both changed by the stress test

    def __init__(self, height):
        self.height, self.on_physics_step = height, None
        with quiet():
            self.model, self.data, self.motors, _ = ip.load_mujoco_with_bam(
                str(scene_file(height)), ip.load_bam_model(ip.BAM_KP_FW, 7.4, None), 0.005, 0.1, ip.BAM_VIN_MIN
            )
            # the duck's own learned balance and recovery policy
            self.balance = ip.PolicyInference(
                self.model,
                self.data,
                str(POLICIES / "velstand.onnx"),
                bam_ctrl=self.motors,
                use_projected_gravity=True,
                new_cmd_obs=True,
            )
        m = self.model
        joint_of = [m.actuator_trnid[i, 0] for i in range(m.nu)]
        actuator = {m.joint(j).name: i for i, j in enumerate(joint_of)}
        self.joints = {name: [(actuator[j], m.joint(j).qposadr[0], sign) for j, sign in parts] for name, parts in JOINTS.items()}
        self.feet = {m.geom("left_foot_collision").id, m.geom("right_foot_collision").id}
        self.mat, self.platform, self.trunk = m.geom("mat").id, m.geom("platform").id, m.body("trunk_base").id
        stand = m.key("STAND")
        self.stand_command = np.array([stand.qpos[m.jnt_qposadr[j]] for j in joint_of])
        self.friction = m.geom_friction.copy()
        self.joint_losses = m.dof_frictionloss.copy(), m.dof_damping.copy()
        # measured in the standing pose, so the start line is at the heel
        mujoco.mj_resetDataKeyframe(m, self.data, stand.id)
        mujoco.mj_forward(m, self.data)
        soles = np.concatenate([self._vertices(g) for g in self.feet])
        self.heel, self.sole = soles[:, 0].min(), soles[:, 2].min()

    def _vertices(self, geom):
        m = self.model
        if m.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = m.geom_dataid[geom]
            points = m.mesh_vert[m.mesh_vertadr[mesh] : m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]]
        else:
            points = np.array(np.meshgrid(*[[-1, 1]] * 3)).T.reshape(-1, 3) * m.geom_size[geom]
        return points @ self.data.geom_xmat[geom].reshape(3, 3).T + self.data.geom_xpos[geom]

    # ---- start states ----
    def start(self, seed):
        m, d, rng = self.model, self.data, np.random.default_rng(seed)
        m.dof_frictionloss[:], m.dof_damping[:] = self.joint_losses  # the motor model rewrites these every step
        mujoco.mj_resetDataKeyframe(m, d, m.key("STAND").id)
        d.qpos[7:] += rng.uniform(-0.02, 0.02, m.nq - 7)
        d.qpos[0] = -self.heel + self.heel_gap + rng.uniform(-0.004, 0.004)
        d.qpos[2] += self.height - self.sole + 0.001
        m.geom_friction[:] = self.friction * rng.uniform(0.85, 1.15)
        self.motors.model.actuator.vin = rng.uniform(7.0, 8.0)
        self.motors.last_ts = 0.0
        self.motors._prev_motor_torque = np.zeros(m.nu)
        self.delay = ip.BamCommandDelay(ip.BAM_DELAY_MIN_LAG + self.extra_lag, ip.BAM_DELAY_MAX_LAG + self.extra_lag, seed)
        self.delay.reset(self.stand_command)
        self.balance.bam_delay = self.delay
        self.balance.last_action = np.zeros_like(self.balance.last_action)
        with quiet():
            self.balance.set_vel_cmd(0.0, 0.0, 0.0)
        self.noise = rng
        self.rotation, self._last_angle = 0.0, None  # radians, + = backward, not wrapped
        self.seen = dict(
            seed=seed,
            airborne_inverted=False,
            bad_inversion=False,
            platform_other=set(),
            left=False,
            touchdown_rot=None,
            first_touch=None,
            touched=set(),
            max_rot=0.0,
            peak_g=0.0,
            side=0.0,
            air_s=0.0,
            air_rot=0.0,
        )
        self.time, self.standing_s, self._takeoff = -SETTLE_S, 0.0, None
        mujoco.mj_forward(m, d)
        while self.time < -1e-9:
            self.step()

    # ---- the scorer ----
    def contacts(self):
        """What touches the platform and the mat: two sets of 'foot' or body names."""
        touching = {self.platform: set(), self.mat: set()}
        for contact in self.data.contact[: self.data.ncon]:
            for surface, geom in ((contact.geom1, contact.geom2), (contact.geom2, contact.geom1)):
                if surface in touching and contact.dist < 0:
                    body = self.model.body(self.model.geom_bodyid[geom]).name
                    # foam swallows a landing foot up to the shin: the lower leg counts as foot
                    foot = geom in self.feet or body.startswith(("ankle_", "leg_"))
                    touching[surface].add("foot" if foot else body)
        return touching[self.platform], touching[self.mat]

    def step(self):
        """One control step."""
        m, d = self.model, self.data
        for _ in range(PHYSICS_STEPS):
            self.delay.apply(self.motors)
            self.motors.update()
            before = d.qvel[:3].copy()
            mujoco.mj_step(m, d)
            attitude = d.xmat[self.trunk].reshape(3, 3)
            angle = math.atan2(attitude[2, 0], attitude[2, 2])
            if self._last_angle is not None:
                self.rotation += (angle - self._last_angle + math.pi) % (2 * math.pi) - math.pi
            self._last_angle = angle
            if self.on_physics_step:
                self.on_physics_step(self)
            if self.time >= 0:
                self._judge(attitude, (d.qvel[:3] - before) / m.opt.timestep)
        self.time += CONTROL_DT

    def _judge(self, attitude, acceleration):
        d, seen, dt = self.data, self.seen, self.model.opt.timestep
        on_platform, on_mat = self.contacts()
        degrees = math.degrees(self.rotation)
        inverted = 150 < degrees < 210
        seen["peak_g"] = max(seen["peak_g"], float(np.linalg.norm(acceleration + [0, 0, 9.81]) / 9.81))
        seen["side"] = max(seen["side"], abs(math.degrees(math.asin(np.clip(attitude[2, 1], -1, 1)))))
        seen["max_rot"] = max(seen["max_rot"], degrees)
        seen["platform_other"] |= on_platform - {"foot"}
        seen["touched"] |= on_mat
        if seen["first_touch"] is None:
            if on_platform:
                self._takeoff = None
                if inverted:
                    seen["airborne_inverted"], seen["bad_inversion"] = False, True
            elif not on_mat:
                if self._takeoff is None:
                    self._takeoff = d.time, degrees
                if inverted:
                    seen["airborne_inverted"] = True
            if on_mat:
                seen["first_touch"], seen["touchdown_rot"] = sorted(on_mat), round(degrees)
                if self._takeoff:
                    seen["left"] = True
                    seen["air_s"], seen["air_rot"] = round(d.time - self._takeoff[0], 3), round(degrees - self._takeoff[1])
        upright = attitude[2, 2] > math.cos(math.radians(30))
        steady = upright and on_mat == {"foot"} and not on_platform and np.linalg.norm(d.qvel[:3]) < 0.15
        self.standing_s = self.standing_s + dt if steady else 0.0

    def result(self):
        r = dict(self.seen)
        r.update(
            touched=sorted(r["touched"]),
            platform_other=sorted(r["platform_other"]),
            end_rot=round(math.degrees(self.rotation)),
            standing_s=round(self.standing_s, 2),
            takeoff_rot=r["touchdown_rot"] - r["air_rot"] if r["left"] else None,
        )
        r["success"] = bool(
            r["left"]
            and r["airborne_inverted"]
            and not r["bad_inversion"]
            and r["first_touch"] == ["foot"]
            and r["standing_s"] >= 1.0
            and 330 <= r["end_rot"] <= 390
        )
        r["clean"] = r["success"] and r["touched"] == ["foot"]
        for key in ("max_rot", "peak_g", "side"):
            r[key] = round(r[key], 1)
        return r

    # ---- what a controller senses and does ----
    def observe(self):
        d, noise = self.data, self.noise
        angles = {
            name: float(np.mean([d.qpos[a] * sign for _, a, sign in parts])) + noise.normal(0, 0.003)
            for name, parts in self.joints.items()
        }
        return dict(
            time_s=max(self.time, 0.0),
            rotation_deg=math.degrees(self.rotation) + noise.normal(0, 0.5),
            rate_dps=-math.degrees(d.qvel[4]) + noise.normal(0, 3),
            accel_g=float(np.linalg.norm(d.qacc[:3] + [0, 0, 9.81]) / 9.81),
            **angles,
        )

    def act(self, action):
        if action.get("balance"):
            self.balance.apply_action(self.balance.infer())
            return
        self.balance.last_action = np.zeros_like(self.balance.last_action)
        command = self.delay.command.copy()
        for name, parts in self.joints.items():
            if action.get(name) is not None:
                target = float(np.clip(float(action[name]), -2.5, 2.5))  # past the limits is allowed, as on the robot
                for i, _, sign in parts:
                    command[i] = target * sign
        self.delay.command = command


def episode(sim, seed, act, trace=None):
    sim.start(seed)
    memory = {}
    while sim.time < END_S:
        obs = sim.observe()
        action = act(obs, memory) or {}
        sim.act(action)
        if trace is not None:
            on_platform, on_mat = sim.contacts()
            touching = [f"platform:{x}" for x in sorted(on_platform)] + [f"mat:{x}" for x in sorted(on_mat)]
            trace.append((obs, dict(action), float(sim.data.qpos[0]), float(sim.data.qpos[2]), "+".join(touching) or "air"))
        sim.step()
    return sim.result()
