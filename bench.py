"""Find-and-kick benchmark: one start distribution, one sensor set, one scorer.

Task: the ball lies 0.35-0.90 m away in any direction. Kick it >= KICK_M with a
real kick (never staged at the foot), without falling, within 60 s of motion.
Contestants see only camera-derived ball estimates and their own odometry; the
scorer alone reads the simulator's ball position.
"""
import contextlib, io, math, os, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "microduck-mcp/src"))
import mujoco
import numpy as np
from microduck_mcp.behavior.machine import Machine
from microduck_mcp.sim.perception import DET_H, DET_W, HEAD_CAM_FOVY_DEG, NOT_SEEN
from microduck_mcp.sim import server as _srv
from microduck_mcp.sim.server import DuckSim

# The tool's orange test also passes the duck's own lit yellow beak when the head
# is down, which then reads as a ball at its feet. Beak and camera are both rigid
# on the head, so blank the pixels the robot itself covers (one mask, rendered
# once). Applies to every contestant.
_detect, SELF_MASK = _srv.detect_ball_pixels, None
def _detect_masked(px, *a, **k):
    if SELF_MASK is not None:
        px = np.where(SELF_MASK[..., None], 0, px)
    return _detect(px, *a, **k)
_srv.detect_ball_pixels = _detect_masked

DT, DECIDE_EVERY = 0.02, 10          # 50 Hz control, 5 Hz decisions (camera rate)
KICK_M, MOVE_BUDGET_S, WALL_BUDGET_S = 0.30, 60.0, 300.0
EVAL_SEEDS = list(range(10_000, 10_030))   # held out: nobody trains on these
quiet = lambda: contextlib.redirect_stdout(io.StringIO())


class BenchSim(DuckSim):
    def __init__(self, camera=True):
        with quiet():
            super().__init__(str(ROOT / "microduck_rl"), str(ROOT / "policies"),
                             "ball", tempfile.mkdtemp(prefix="duckbench-"))
        self.camera, self.noise = camera, np.random.default_rng(0)
        if camera:
            self._mask_self()
        self.start(0)

    def _mask_self(self):
        global SELF_MASK
        head = self.model.cam_bodyid[self._head_cam_id]
        r = mujoco.Renderer(self.model, height=DET_H, width=DET_W)
        r.enable_segmentation_rendering()
        m = np.zeros((DET_H, DET_W), bool)
        jaw = {b for b in range(self.model.nbody) if b == head or self.model.body_parentid[b] == head}
        r.update_scene(self.data, camera=self._head_cam_id)
        seg = r.render()
        geom = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
        m |= np.isin(geom, [g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] in jaw])
        r.close()
        for _ in range(4):                            # 4 px margin for shading and beak flex
            m[1:] |= m[:-1]; m[:-1] |= m[1:]; m[:, 1:] |= m[:, :-1]; m[:, :-1] |= m[:, 1:]
        SELF_MASK = m

    # ---- start states ----
    def start(self, seed, rep=0):
        rng = np.random.default_rng(seed)
        self.policy.bam_delay.rng = np.random.default_rng([seed, rep])    # motor delay: was unseeded, so replays differed
        self.noise = np.random.default_rng(seed + 1)
        r, th = rng.uniform(0.35, 0.90), rng.uniform(-math.pi, math.pi)
        self.score = dict(seed=seed, done=False, success=False, reason=None, kicks=0,
                          move_s=0.0, best_kick_m=0.0, sim_s=0.0)
        self._kick = None
        off, self._det_off = self._det_off, True      # no render at the old ball position
        with quiet():
            self._handle_reset()
        self._det_off = off
        a = self.policy.ball_qpos_adr
        self.data.qpos[a:a + 2] = r * math.cos(th), r * math.sin(th)
        mujoco.mj_forward(self.model, self.data)
        self._last_w = None
        self._look()

    # ---- sensing: the real rendered detector, or its geometric twin for PPO ----
    def _look(self):
        if self.camera:
            self._detect_ball()
        else:
            self._geometric_ball()
        s = self._ball_seen
        if s["visible"]:
            x, y, yaw = self.pose()
            f, l = s["est_forward_m"], s["est_left_m"]
            self._last_w = (x + math.cos(yaw) * f - math.sin(yaw) * l,
                            y + math.sin(yaw) * f + math.cos(yaw) * l)

    def _geometric_ball(self):
        c = self._head_cam_id
        ball = self.ball()
        ray = self.data.cam_xmat[c].reshape(3, 3).T @ (ball - self.data.cam_xpos[c])
        t = math.tan(math.radians(HEAD_CAM_FOVY_DEG / 2))
        x, y, yaw = self.pose()
        if ray[2] >= -0.02:
            self._ball_seen = dict(NOT_SEEN)
            return
        # The detector reads range from blob area, so a ball cropped by the frame
        # edge looks smaller and therefore farther: same here.
        rad = 0.035 / -ray[2]
        u, v = ray[0] / -ray[2], ray[1] / -ray[2]
        half_w = t * DET_W / DET_H
        # The beak hides everything below an arc (read off rendered frames).
        floor = -t * (0.70 - 0.75 * min(1.0, abs(u) / half_w) ** 2)
        frac = (np.clip((half_w + rad - abs(u)) / (2 * rad), 0, 1)
                * np.clip((t + rad - v) / (2 * rad), 0, 1)
                * np.clip((v + rad - floor) / (2 * rad), 0, 1))
        if frac < 0.05:
            self._ball_seen = dict(NOT_SEEN)
            return
        k = (1.04 + self.noise.normal(0, 0.04)) / math.sqrt(frac)
        cam = self.data.cam_xpos[c]
        dx, dy = cam[0] + k * (ball[0] - cam[0]) - x, cam[1] + k * (ball[1] - cam[1]) - y
        self._ball_track.append((self.sim_time, x + dx, y + dy))
        while self.sim_time - self._ball_track[0][0] > 0.6:
            self._ball_track.popleft()
        t0, x0, y0 = self._ball_track[0]
        span = self.sim_time - t0
        self._ball_seen = {**NOT_SEEN, "visible": True,
            "est_forward_m": math.cos(yaw) * dx + math.sin(yaw) * dy,
            "est_left_m": -math.sin(yaw) * dx + math.cos(yaw) * dy,
            "speed_mps": math.hypot(x + dx - x0, y + dy - y0) / span if span >= 0.25 else None}
        self._ball_seen_t = self.sim_time

    def sense(self):
        self._det_step += 1
        if self._det_step % DECIDE_EVERY == 0:
            self._look()
        self._judge()

    def pose(self):
        a = self.qpos_adr
        w, i, j, k = self.data.qpos[a + 3:a + 7]
        return (float(self.data.qpos[a]), float(self.data.qpos[a + 1]),
                math.atan2(2 * (w * k + i * j), 1 - 2 * (j * j + k * k)))

    def ball(self):
        a = self.policy.ball_qpos_adr
        return self.data.qpos[a:a + 3].copy()

    def observe(self):
        """What a contestant may know. Ball position is the last camera sighting,
        carried forward by the robot's own odometry; None until first seen."""
        x, y, yaw = self.pose()
        f = l = None
        if self._last_w is not None:
            dx, dy = self._last_w[0] - x, self._last_w[1] - y
            f, l = math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy
        s = self._ball_seen
        return dict(ball_visible=bool(s["visible"]), ball_forward_m=f, ball_left_m=l,
                    ball_age_s=self.sim_time - self._ball_seen_t if f is not None else None,
                    ball_speed_mps=s.get("speed_mps"), kicking=self.policy.behavior_mode is not None,
                    head_down=float(self.policy.head_offset[1]),
                    x_m=x, y_m=y, yaw_rad=yaw, time_s=self.sim_time)

    def act(self, vx=0.0, wz=0.0, head_down=0.0, kick=None):
        if self.policy.behavior_mode is not None:
            return                                    # a kick runs its 3 s uninterrupted
        self._set_head_offset([0.0, float(np.clip(head_down, 0, 0.6)), 0.0, 0.0])
        if kick in ("left", "right"):
            self._handle_trick(f"kick_{kick}", stage_ball=False)
        else:
            self.handle(dict(cmd="set_velocity", vx=float(vx), vy=0.0, wz=float(wz)))

    # ---- the one scorer ----
    def _judge(self):
        s, p = self.score, self.policy
        if s["done"]:
            return
        s["sim_s"] = round(self.sim_time, 2)
        kicking = p.behavior_mode in ("kick_left", "kick_right")
        if kicking or np.any(np.abs(p.vel_cmd) > 1e-3):
            s["move_s"] += DT
        b = self.ball()
        if kicking and self._kick is None:
            a = p.ball_qvel_adr
            still = float(np.linalg.norm(self.data.qvel[a:a + 2])) < 0.10
            self._kick = (b, still)                   # a rolling ball does not count
            s["kicks"] += 1
        if self._kick is not None:
            d = float(np.linalg.norm(b[:2] - self._kick[0][:2])) if self._kick[1] else 0.0
            s["best_kick_m"] = round(max(s["best_kick_m"], d), 3)
            if not kicking:
                self._kick = None
        if p.get_projected_gravity()[2] > -0.7:
            s.update(done=True, reason="fell")
        elif s["best_kick_m"] >= KICK_M:
            s.update(done=True, success=True, reason="kicked")
        elif s["move_s"] > MOVE_BUDGET_S or self.sim_time > WALL_BUDGET_S:
            s.update(done=True, reason="out of time")

    def tick(self):
        self.policy.update_behavior(DT)
        self.policy_step()
        self.physics_step()
        self.sim_time += DT
        self.sense()
        self.machine_tick()


def episode(sim, seed, controller=None, machine=None, trace=None, rep=0):
    """controller: fn(obs, memory_dict) -> dict(vx, wz, head_down, kick)."""
    sim.start(seed, rep)
    sim.machine, mem, i = None, {}, 0
    if machine:
        sim.machine = Machine.load(machine)
        sim.machine.enter(sim.machine.current, 0.0)
        sim.machine.armed = True
    with quiet():
        while not sim.score["done"] and sim.sim_time < 2 * MOVE_BUDGET_S:
            if controller and i % DECIDE_EVERY == 0:
                o = sim.observe()
                try:
                    a = controller(o, mem) or {}
                    sim.act(**a)
                except Exception as e:
                    sim.score.update(done=True, reason=f"controller error: {e!r}"[:200])
                    break
                if trace is not None:
                    trace.append((o, a))
            sim.tick()
            i += 1
    if not sim.score["done"]:
        sim.score.update(done=True, reason="out of time")
    return dict(sim.score)
