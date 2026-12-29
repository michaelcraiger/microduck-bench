"""Find-and-kick: the simulator, what a controller may sense, and the scorer.

A ball lies 0.35-0.90 m away in any direction. Kick it at least 0.30 m with a real kick, without falling,
within 60 s of motion. Controllers see only camera-derived ball estimates and the robot's own odometry;
the scorer alone reads the simulator's ball position.
"""

import contextlib
import io
import math
import tempfile

import mujoco
import numpy as np
from microduck_mcp.behavior.machine import Machine
from microduck_mcp.sim import server
from microduck_mcp.sim.perception import DET_H, DET_W, HEAD_CAM_FOVY_DEG, NOT_SEEN

from duckbench.paths import MICRODUCK_RL, POLICIES

DT = 0.02  # 50 Hz control
DECIDE_EVERY = 10  # 5 Hz decisions, the camera's rate
KICK_M, MOVE_BUDGET_S, TOTAL_BUDGET_S = 0.30, 60.0, 300.0
MAX_SPEED, MAX_TURN, MAX_HEAD_DOWN = 0.3, 1.5, 0.6
BALL_RADIUS = 0.035

# The detector's orange test also passes the duck's own lit yellow beak when the head is down, which then reads
# as a ball at its feet. Beak and camera are both rigid on the head, so blank the pixels the robot itself covers.
_detect, _self_mask = server.detect_ball_pixels, None


def _detect_masked(pixels, *args, **kwargs):
    if _self_mask is not None:
        pixels = np.where(_self_mask[..., None], 0, pixels)
    return _detect(pixels, *args, **kwargs)


server.detect_ball_pixels = _detect_masked


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


def to_body(dx, dy, yaw):
    """World offset -> (forward, left) of a robot facing `yaw`."""
    return math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy


def to_world(forward, left, yaw, x=0.0, y=0.0):
    """(forward, left) of a robot at x, y facing `yaw` -> world position."""
    return x + math.cos(yaw) * forward - math.sin(yaw) * left, y + math.sin(yaw) * forward + math.cos(yaw) * left


class KickSim(server.DuckSim):
    def __init__(self, camera=True):
        """camera=False replaces the rendered detector with a geometric stand-in, about 10x faster, for training."""
        with quiet():
            super().__init__(str(MICRODUCK_RL), str(POLICIES), "ball", tempfile.mkdtemp(prefix="duckbench-"))
        self.camera, self.noise = camera, np.random.default_rng(0)
        if camera:
            self._mask_self()
        self.start(0)

    def _mask_self(self):
        global _self_mask
        head = self.model.cam_bodyid[self._head_cam_id]
        head_bodies = [b for b in range(self.model.nbody) if head in (b, self.model.body_parentid[b])]
        head_geoms = [g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] in head_bodies]
        renderer = mujoco.Renderer(self.model, height=DET_H, width=DET_W)
        renderer.enable_segmentation_rendering()
        renderer.update_scene(self.data, camera=self._head_cam_id)
        seen = renderer.render()
        renderer.close()
        geoms = np.where(seen[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seen[..., 0], -1)
        mask = np.isin(geoms, head_geoms)
        for _ in range(4):  # 4 px margin for shading and beak flex
            mask[1:] |= mask[:-1]
            mask[:-1] |= mask[1:]
            mask[:, 1:] |= mask[:, :-1]
            mask[:, :-1] |= mask[:, 1:]
        _self_mask = mask

    # ---- start states ----
    def start(self, seed, repeat=0):
        rng = np.random.default_rng(seed)
        self.policy.bam_delay.rng = np.random.default_rng([seed, repeat])  # motor delay
        self.noise = np.random.default_rng(seed + 1)
        distance, angle = rng.uniform(0.35, 0.90), rng.uniform(-math.pi, math.pi)
        self.score = dict(seed=seed, done=False, success=False, reason=None, kicks=0, move_s=0.0, best_kick_m=0.0, sim_s=0.0)
        self._kick = None
        detector_off, self._det_off = self._det_off, True  # no render at the old ball position
        with quiet():
            self._handle_reset()
        self._det_off = detector_off
        a = self.policy.ball_qpos_adr
        self.data.qpos[a : a + 2] = distance * math.cos(angle), distance * math.sin(angle)
        mujoco.mj_forward(self.model, self.data)
        self._last_ball = None  # world position of the last sighting
        self._look()

    # ---- sensing ----
    def _look(self):
        if self.camera:
            self._detect_ball()
        else:
            self._geometric_ball()
        seen = self._ball_seen
        if seen["visible"]:
            x, y, yaw = self.pose()
            self._last_ball = to_world(seen["est_forward_m"], seen["est_left_m"], yaw, x, y)

    def _geometric_ball(self):
        camera, ball = self.data.cam_xpos[self._head_cam_id], self.ball()
        ray = self.data.cam_xmat[self._head_cam_id].reshape(3, 3).T @ (ball - camera)
        if ray[2] >= -0.02:
            self._ball_seen = dict(NOT_SEEN)
            return
        # The detector reads range from blob area, so a ball cropped by the frame edge looks smaller
        # and therefore farther: same here.
        half_h = math.tan(math.radians(HEAD_CAM_FOVY_DEG / 2))
        half_w = half_h * DET_W / DET_H
        radius = BALL_RADIUS / -ray[2]
        u, v = ray[0] / -ray[2], ray[1] / -ray[2]
        # The beak hides everything below an arc (read off rendered frames).
        floor = -half_h * (0.70 - 0.75 * min(1.0, abs(u) / half_w) ** 2)
        visible = (
            np.clip((half_w + radius - abs(u)) / (2 * radius), 0, 1)
            * np.clip((half_h + radius - v) / (2 * radius), 0, 1)
            * np.clip((v + radius - floor) / (2 * radius), 0, 1)
        )
        if visible < 0.05:
            self._ball_seen = dict(NOT_SEEN)
            return
        stretch = (1.04 + self.noise.normal(0, 0.04)) / math.sqrt(visible)
        x, y, yaw = self.pose()
        dx, dy = camera[0] + stretch * (ball[0] - camera[0]) - x, camera[1] + stretch * (ball[1] - camera[1]) - y
        self._ball_track.append((self.sim_time, x + dx, y + dy))
        while self.sim_time - self._ball_track[0][0] > 0.6:
            self._ball_track.popleft()
        t0, x0, y0 = self._ball_track[0]
        span = self.sim_time - t0
        forward, left = to_body(dx, dy, yaw)
        self._ball_seen = {
            **NOT_SEEN,
            "visible": True,
            "est_forward_m": forward,
            "est_left_m": left,
            "speed_mps": math.hypot(x + dx - x0, y + dy - y0) / span if span >= 0.25 else None,
        }
        self._ball_seen_t = self.sim_time

    def sense(self):
        self._det_step += 1
        if self._det_step % DECIDE_EVERY == 0:
            self._look()
        self._judge()

    def pose(self):
        a = self.qpos_adr
        w, i, j, k = self.data.qpos[a + 3 : a + 7]
        return (float(self.data.qpos[a]), float(self.data.qpos[a + 1]), math.atan2(2 * (w * k + i * j), 1 - 2 * (j * j + k * k)))

    def ball(self):
        a = self.policy.ball_qpos_adr
        return self.data.qpos[a : a + 3].copy()

    def observe(self):
        """What a controller may know. The ball is the last camera sighting, carried forward by odometry."""
        x, y, yaw = self.pose()
        forward = left = age = None
        if self._last_ball is not None:
            forward, left = to_body(self._last_ball[0] - x, self._last_ball[1] - y, yaw)
            age = self.sim_time - self._ball_seen_t
        seen = self._ball_seen
        return dict(
            ball_visible=bool(seen["visible"]),
            ball_forward_m=forward,
            ball_left_m=left,
            ball_age_s=age,
            ball_speed_mps=seen.get("speed_mps"),
            kicking=self.policy.behavior_mode is not None,
            head_down=float(self.policy.head_offset[1]),
            x_m=x,
            y_m=y,
            yaw_rad=yaw,
            time_s=self.sim_time,
        )

    def act(self, vx=0.0, wz=0.0, head_down=0.0, kick=None):
        if self.policy.behavior_mode is not None:
            return  # a kick runs its 3 s uninterrupted
        self._set_head_offset([0.0, float(np.clip(head_down, 0, MAX_HEAD_DOWN)), 0.0, 0.0])
        if kick in ("left", "right"):
            self._handle_trick(f"kick_{kick}", stage_ball=False)
        else:
            self.handle(dict(cmd="set_velocity", vx=float(vx), vy=0.0, wz=float(wz)))

    # ---- the scorer ----
    def _judge(self):
        score, policy = self.score, self.policy
        if score["done"]:
            return
        score["sim_s"] = round(self.sim_time, 2)
        kicking = policy.behavior_mode in ("kick_left", "kick_right")
        if kicking or np.any(np.abs(policy.vel_cmd) > 1e-3):
            score["move_s"] += DT
        ball = self.ball()
        if kicking and self._kick is None:
            a = policy.ball_qvel_adr
            still = float(np.linalg.norm(self.data.qvel[a : a + 2])) < 0.10
            self._kick = ball, still  # kicking a rolling ball does not count
            score["kicks"] += 1
        if self._kick is not None:
            start, still = self._kick
            moved = float(np.linalg.norm(ball[:2] - start[:2])) if still else 0.0
            score["best_kick_m"] = round(max(score["best_kick_m"], moved), 3)
            if not kicking:
                self._kick = None
        if policy.get_projected_gravity()[2] > -0.7:
            score.update(done=True, reason="fell")
        elif score["best_kick_m"] >= KICK_M:
            score.update(done=True, success=True, reason="kicked")
        elif score["move_s"] > MOVE_BUDGET_S or self.sim_time > TOTAL_BUDGET_S:
            score.update(done=True, reason="out of time")

    def tick(self):
        self.policy.update_behavior(DT)
        self.policy_step()
        self.physics_step()
        self.sim_time += DT
        self.sense()
        self.machine_tick()


def episode(sim, seed, act, trace=None, repeat=0, on_tick=None):
    """`act`: a controller, or a hand-written state machine."""
    sim.start(seed, repeat)
    sim.machine, memory, ticks = None, {}, 0
    if isinstance(act, Machine):
        sim.machine, act = act, None
        sim.machine.enter(sim.machine.current, 0.0)
        sim.machine.armed = True
    with quiet():
        while not sim.score["done"] and sim.sim_time < 2 * MOVE_BUDGET_S:
            if act and ticks % DECIDE_EVERY == 0:
                obs = sim.observe()
                try:
                    action = act(obs, memory) or {}
                    sim.act(**action)
                except Exception as e:
                    sim.score.update(done=True, reason=f"controller error: {e!r}"[:200])
                    break
                if trace is not None:
                    trace.append((obs, action))
            sim.tick()
            ticks += 1
            if on_tick:
                on_tick(sim)
    if not sim.score["done"]:
        sim.score.update(done=True, reason="out of time")
    return dict(sim.score)
