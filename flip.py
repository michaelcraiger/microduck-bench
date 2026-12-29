"""Backflip benchmark: the duck stands on a platform with its back to the drop, over a gym mat.

Real servo model (metal/plastic XL330 mix, battery sag, 15-30 ms command delay). A controller gets only
what the robot senses. The scorer reads the simulator. Success = left the platform, went upside down
touching nothing, first touched the mat with a foot, and ended standing on its feet only for the last second.
"""
import contextlib, io, math, os, sys, tempfile
from pathlib import Path
import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "microduck_rl/scripts"))
import infer_policy as ip

JOINTS = ("hip", "knee", "ankle", "neck", "head")
CTRL_DT, SUB, END_S = 0.02, 4, 5.0
EVAL_SEEDS = list(range(20_000, 20_030))
SCENE = '''<mujoco model="flip"><include file="robot_allcollisions.xml"/>
<visual><headlight diffuse=".6 .6 .6" ambient=".35 .35 .35" specular="0 0 0"/><global offwidth="1280" offheight="960"/></visual>
<asset><texture type="skybox" builtin="gradient" rgb1=".3 .5 .7" rgb2="0 0 0" width="512" height="3072"/>
<texture type="2d" name="g" builtin="checker" mark="edge" rgb1=".2 .3 .4" rgb2=".1 .2 .3" markrgb=".8 .8 .8" width="300" height="300"/>
<material name="g" texture="g" texuniform="true" texrepeat="5 5"/></asset>
<worldbody><light pos="0 0 3.5" dir="0 0 -1" directional="true"/>
<geom name="floor" type="plane" size="0 0 .05" pos="0 0 -.1" material="g"/>
<geom name="mat" type="box" size="1.2 .6 .05" pos="-.6 0 -.05" rgba=".85 .35 .3 1" priority="1" friction="1 .005 .0001" solref=".02 1" solimp=".6 .95 .03"/>
%s</worldbody>
<keyframe><key name="STAND" qpos="0 0 .12 1 0 0 0  0 -.087266 -.457924 -.00494 .452984  .349066 .349066 0 0 0  0 .087266 .457924 .00494 -.452984"/></keyframe></mujoco>'''
PLATFORM = '<geom name="platform" type="box" size=".25 .25 %g" pos="%g 0 %g" rgba=".75 .6 .4 1"/>'
HEEL_GAP = 0.01


class FlipSim:
    def __init__(self, height):
        self.h, self.on_sub = height, None
        f = HERE / "flip_model" / f"_scene_{height:g}.xml"
        plat = PLATFORM % (height / 2, 0.25, height / 2) if height > 0 else ""
        if not f.exists() or f.read_text() != SCENE % plat:          # many processes start at once: never leave it half-written
            tmp = f.with_name(f"{f.stem}_{os.getpid()}.tmp"); tmp.write_text(SCENE % plat); tmp.replace(f)
        with contextlib.redirect_stdout(io.StringIO()):
            self.m, self.d, self.ctl, names = ip.load_mujoco_with_bam(
                str(f), ip.load_bam_model(ip.BAM_KP_FW, 7.4, None), 0.005, 0.1, ip.BAM_VIN_MIN)
        m = self.m
        j = lambda n: m.joint(n).qposadr[0]
        act = lambda n: next(i for i in range(m.nu) if m.joint(m.actuator_trnid[i, 0]).name == n)
        self.map = [(k, [(act(a), j(a), s) for a, s in ps]) for k, ps in dict(
            hip=[("left_hip_pitch", 1), ("right_hip_pitch", -1)], knee=[("left_knee", 1), ("right_knee", -1)],
            ankle=[("left_ankle", 1), ("right_ankle", -1)], neck=[("neck_pitch", 1)], head=[("head_pitch", 1)]).items()]
        with contextlib.redirect_stdout(io.StringIO()):       # the duck's own learned balance/recovery policy
            self.bal = ip.PolicyInference(m, self.d, str(HERE.parent / "policies/velstand.onnx"), bam_ctrl=self.ctl,
                                          use_projected_gravity=True, new_cmd_obs=True)
        self.feet = {m.geom("left_foot_collision").id, m.geom("right_foot_collision").id}
        self.mat = m.geom("mat").id
        self.plat = m.geom("platform").id if height > 0 else -1
        self.stand_ctrl = np.array([m.key("STAND").qpos[m.jnt_qposadr[m.actuator_trnid[i, 0]]] for i in range(m.nu)])
        self.lim = {k: tuple(m.jnt_range[m.actuator_trnid[ps[0][0], 0]]) for k, ps in self.map}
        self.fric0, self.trunk = m.geom_friction.copy(), m.body("trunk_base").id
        self.dof0 = m.dof_frictionloss.copy(), m.dof_damping.copy()
        # heel position in the standing pose, so the start line is measured at the heel
        mujoco.mj_resetDataKeyframe(m, self.d, m.key("STAND").id); mujoco.mj_forward(m, self.d)
        self.heel = min(self._foot_minx(g) for g in self.feet); self.sole = min(self._foot_minz(g) for g in self.feet)

    def _verts(self, g):
        m = self.m
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            i = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
        else:
            v = np.array(np.meshgrid(*[[-1, 1]] * 3)).T.reshape(-1, 3) * m.geom_size[g]
        return v @ self.d.geom_xmat[g].reshape(3, 3).T + self.d.geom_xpos[g]
    def _foot_minx(self, g): return self._verts(g)[:, 0].min()
    def _foot_minz(self, g): return self._verts(g)[:, 2].min()

    def start(self, seed):
        m, d, r = self.m, self.d, np.random.default_rng(seed)
        m.dof_frictionloss[:], m.dof_damping[:] = self.dof0     # the motor model rewrites these every step: do not start on the last attempt's
        mujoco.mj_resetDataKeyframe(m, d, m.key("STAND").id)
        d.qpos[7:] += r.uniform(-.02, .02, m.nq - 7)
        d.qpos[0] = -self.heel + HEEL_GAP + r.uniform(-.004, .004)
        d.qpos[2] += self.h - self.sole + .001
        m.geom_friction[:] = self.fric0 * r.uniform(.85, 1.15)
        self.ctl.model.actuator.vin = r.uniform(7.0, 8.0)
        self.ctl.last_ts = 0.0; self.ctl._prev_motor_torque = np.zeros(m.nu)
        self.delay = ip.BamCommandDelay(ip.BAM_DELAY_MIN_LAG, ip.BAM_DELAY_MAX_LAG, seed); self.delay.reset(self.stand_ctrl)
        self.bal.bam_delay = self.delay; self.bal.last_action = np.zeros_like(self.bal.last_action); 
        with contextlib.redirect_stdout(io.StringIO()): self.bal.set_vel_cmd(0., 0., 0.)
        self.noise, self.rot, self._last, self.acc = r, 0.0, None, 1.0
        self.s = dict(seed=seed, airborne_inverted=False, bad_inversion=False, platform_other=set(), left=False, touchdown_rot=None, first_touch=None, touched=set(), max_rot=0.0,
                      peak_g=0.0, side=0.0, air_s=0.0, air_rot=0.0)
        self.t, self.good, self._takeoff = -0.4, 0.0, None
        mujoco.mj_forward(m, d)
        while self.t < -1e-9: self._ctrl_step()
        self.rot0 = self.rot
        return self

    def contacts(self):
        """Who touches the platform / the mat: sets of 'foot' / body names."""
        out = {self.plat: set(), self.mat: set()}
        for c in self.d.contact[:self.d.ncon]:
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if a in out and c.dist < 0:
                    n = self.m.body(self.m.geom_bodyid[b]).name
                    # foam swallows a landing foot up to the shin: lower leg counts as foot
                    out[a].add("foot" if b in self.feet or n.startswith(("ankle_", "leg_")) else n)
        return out.get(self.plat, set()) if self.plat >= 0 else set(), out[self.mat]

    def _ctrl_step(self):
        m, d, s = self.m, self.d, self.s
        v0 = d.cvel[self.trunk, 3:].copy()
        for _ in range(SUB):
            self.delay.apply(self.ctl); self.ctl.update()
            v = d.qvel[:3].copy(); mujoco.mj_step(m, d)
            s["peak_g"] = max(s["peak_g"], float(np.linalg.norm((d.qvel[:3] - v) / m.opt.timestep + [0, 0, 9.81]) / 9.81)) if self.t >= 0 else 0.0
            R = d.xmat[self.trunk].reshape(3, 3)
            a = math.atan2(R[2, 0], R[2, 2])                     # + = backward (nose up)
            if self._last is not None:
                self.rot += (a - self._last + math.pi) % (2 * math.pi) - math.pi
            self._last = a
            if self.on_sub: self.on_sub(self)
            if self.t < 0: continue
            on_p, on_m = self.contacts(); deg = math.degrees(self.rot)
            s["side"] = max(s["side"], abs(math.degrees(math.asin(np.clip(R[2, 1], -1, 1))))); s["max_rot"] = max(s["max_rot"], deg)
            free = not on_p and not on_m
            s["platform_other"] |= on_p - {"foot"}
            if s["first_touch"] is None:
                if free:
                    if self._takeoff is None: self._takeoff = (d.time, deg)
                    if 150 < deg < 210: s["airborne_inverted"] = True
                elif on_p:
                    self._takeoff = None
                    if 150 < deg < 210: s["airborne_inverted"] = False; s["bad_inversion"] = True
                if on_m:
                    s["first_touch"], s["touchdown_rot"] = sorted(on_m), round(deg)
                    if self._takeoff: s["left"], s["air_s"], s["air_rot"] = True, round(d.time - self._takeoff[0], 3), round(deg - self._takeoff[1])
            s["touched"] |= on_m
            up = (R[2, 2] > math.cos(math.radians(30)) and on_m == {"foot"} and not on_p and np.linalg.norm(d.qvel[:3]) < .15)
            self.good = self.good + m.opt.timestep if up else 0.0
        self.t += CTRL_DT

    def observe(self):
        d, n = self.d, self.noise
        q = {k: float(np.mean([d.qpos[a] * s for _, a, s in ps])) + n.normal(0, .003) for k, ps in self.map}
        return dict(time_s=max(self.t, 0.0), rotation_deg=math.degrees(self.rot) + n.normal(0, .5),
                    rate_dps=-math.degrees(d.qvel[4]) + n.normal(0, 3), accel_g=self._accel(), **q)

    def _accel(self):
        d = self.d
        return float(np.linalg.norm(d.qacc[:3] + [0, 0, 9.81]) / 9.81)

    def act(self, a):
        if a.get("balance"):
            self.bal.apply_action(self.bal.infer())
            return
        self.bal.last_action = np.zeros_like(self.bal.last_action)
        c = self.delay.command.copy()
        for k, ps in self.map:
            v = a.get(k)
            if v is None: continue
            v = float(np.clip(float(v), -2.5, 2.5))                 # overshoot past the limits is allowed, as on the robot
            for i, _, s in ps: c[i] = v * s
        self.delay.command = c

    def result(self):
        s = dict(self.s); s["touched"] = sorted(s["touched"]); s["platform_other"] = sorted(s["platform_other"]); s["end_rot"] = round(math.degrees(self.rot)); s["standing_s"] = round(self.good, 2)
        s["takeoff_rot"] = s["touchdown_rot"] - s["air_rot"] if s["left"] else None
        s["success"] = bool(s["left"] and s["airborne_inverted"] and not s["bad_inversion"] and s["first_touch"] == ["foot"] and s["standing_s"] >= 1.0 and 330 <= s["end_rot"] <= 390)
        s["clean"] = s["success"] and s["touched"] == ["foot"]
        for k in ("max_rot", "peak_g", "side"): s[k] = round(s[k], 1)
        return s


def episode(sim, seed, act, trace=None, frame=None):
    sim.start(seed); mem = {}
    while sim.t < END_S:
        o = sim.observe(); a = act(o, mem) or {}; sim.act(a)
        if trace is not None:
            p, mt = sim.contacts(); z = sim.d.qpos[2]
            trace.append((o, dict(a), float(sim.d.qpos[0]), float(z), "+".join([f"platform:{x}" for x in sorted(p)] + [f"mat:{x}" for x in sorted(mt)]) or "air"))
        sim._ctrl_step()
        if frame: frame(sim)
    return sim.result()
