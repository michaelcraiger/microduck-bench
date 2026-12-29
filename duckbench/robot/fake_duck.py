"""A stand-in for the duck's software: our simulator behind robotd's and mediad's message formats.

    python -m duckbench.robot.fake_duck <seed> [speed]     prints its socket paths

NOT Pollen's robotd: it checks the bridge's messages, geometry and timing. Unknown methods or fields are refused,
walk requests expire after 0.5 s, a kick holds the robot for 0.5 s, and ball looks arrive late and noisy.
"""

import json
import math
import os
import queue
import socket
import sys
import tempfile
import threading
import time

import mujoco
import numpy as np

from duckbench.tasks.kick.sim import DECIDE_EVERY, KickSim, quiet

KICK_HOLD, DEADMAN, LOOK_LATE = 0.5, 0.5, 0.08
FIELDS = {
    "robot.subscribe": {"hz"},
    "robot.move": {"vx", "vy", "vyaw"},
    "robot.head": {"neck_pitch", "head_pitch", "head_yaw", "head_roll", "alpha"},
    "robot.do": {"skill", "command"},
    "robot.stop": set(),
    "media.ball": {"u_min", "v_min", "y_min", "min_cells", "min_fill", "max_aspect", "search_hz", "track_hz"},
}
CV2 = np.diag([1.0, -1.0, -1.0])  # MuJoCo camera axes -> OpenCV's


class FakeDuck:
    def __init__(self, seed, kick_hold=KICK_HOLD):
        self.sim = KickSim(camera=True)
        self.sim.start(seed)
        self.sim.policy.behavior_durations.update(kick_left=kick_hold, kick_right=kick_hold)
        self.dir = tempfile.mkdtemp(prefix="fd")
        self.q, self.subs, self.eyes = queue.Queue(), [], []
        self.move_t, self.head, self.late, self.errors, self.rng = -9.0, np.zeros(4), [], [], np.random.default_rng(seed)
        self.yaw0, self.off = self.rng.uniform(-3, 3), self.rng.uniform(-2, 2, 2)  # odometry starts anywhere
        for name in ("robotd.sock", "media.sock"):
            s = socket.socket(socket.AF_UNIX)
            s.bind(os.path.join(self.dir, name))
            s.listen()
            threading.Thread(target=self._serve, args=(s, name), daemon=True).start()

    def _serve(self, srv, name):
        while True:
            c, _ = srv.accept()
            threading.Thread(target=self._client, args=(c, name), daemon=True).start()

    def _client(self, c, name):
        try:
            for line in c.makefile("r"):
                self.q.put((c, name, json.loads(line)))
        except (OSError, ValueError):
            pass

    def _tell(self, c, m):
        try:
            c.sendall((json.dumps(m) + "\n").encode())
        except OSError:
            pass

    def _handle(self, c, name, m):
        k, p, s = m["method"], m.get("params") or {}, self.sim
        err = None
        if k not in FIELDS or (k == "media.ball") != (name == "media.sock"):
            err = "method not found: " + k
        elif set(p) - FIELDS[k]:
            err = f"unknown field {set(p) - FIELDS[k]}"
        elif k == "robot.subscribe":
            self.subs.append(c)
        elif k == "media.ball":
            self.eyes.append(c)
        elif k == "robot.move":
            self.move_t = s.sim_time
            if s.policy.behavior_mode is None:
                s.handle(dict(cmd="set_velocity", vx=p["vx"], vy=p["vy"], wz=p["vyaw"]))
        elif k == "robot.head":
            self.head = np.array([p[j] for j in ("neck_pitch", "head_pitch", "head_yaw", "head_roll")])
        elif k == "robot.stop":
            s.handle(dict(cmd="set_velocity", vx=0.0, vy=0.0, wz=0.0))
        elif k == "robot.do":
            if s.policy.behavior_mode is not None:
                err = "a scripted move is already running"
            else:
                s._handle_trick(p["skill"], stage_ball=False)
        if err:
            self.errors.append(err)
        if "id" in m:
            self._tell(
                c, dict(jsonrpc="2.0", id=m["id"], **({"error": dict(code=-32601, message=err)} if err else {"result": None}))
            )

    def _world(self, xy):
        c, s = math.cos(self.yaw0), math.sin(self.yaw0)
        return c * xy[0] - s * xy[1] + self.off[0], s * xy[0] + c * xy[1] + self.off[1]

    def state(self):
        s, d = self.sim, self.sim.data
        x, y, yaw = s.pose()
        a = s.qpos_adr
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, d.qpos[a + 3 : a + 7])
        R = R.reshape(3, 3)
        c = s._head_cam_id
        quat = lambda M: (lambda q: (mujoco.mju_mat2Quat(q, M.flatten()), q.tolist())[1])(np.zeros(4))
        turn = np.array(
            [[math.cos(self.yaw0), -math.sin(self.yaw0), 0], [math.sin(self.yaw0), math.cos(self.yaw0), 0], [0, 0, 1]]
        )
        g = s.policy.get_projected_gravity()
        mode = s.policy.behavior_mode
        return dict(
            t=s.sim_time,
            policy=mode or ("walk" if np.any(np.abs(s.policy.vel_cmd) > 1e-3) else "stand"),
            safety=dict(fallen=bool(g[2] > -0.5), limp=False, gravity=[float(v) for v in g]),
            odom=dict(position=[*self._world((x, y)), float(d.qpos[a + 2])], yaw=yaw + self.yaw0),
            imu=dict(quat=quat(turn @ R)),
            frames=dict(
                camera=dict(
                    pos=(R.T @ (d.cam_xpos[c] - d.qpos[a : a + 3])).tolist(), quat=quat(R.T @ d.cam_xmat[c].reshape(3, 3) @ CV2)
                )
            ),
        )

    def look(self):
        """What mediad would say: seen comes from the rendered image, the direction from geometry plus noise."""
        s = self.sim
        c = s._head_cam_id
        if not s._ball_seen["visible"]:
            return dict(seen=False)
        r = CV2 @ (s.data.cam_xmat[c].reshape(3, 3).T @ (s.ball() - s.data.cam_xpos[c]))
        return dict(seen=True, ray=[float(r[0] / r[2] + self.rng.normal(0, 0.01)), float(r[1] / r[2] + self.rng.normal(0, 0.01))])

    def run(self, speed=1.0, until=None):
        s, i, t0, w0 = self.sim, 0, self.sim.sim_time, time.monotonic()
        while not (until and until(self)):
            while not self.q.empty():
                self._handle(*self.q.get())
            if s.sim_time - self.move_t > DEADMAN:
                s.handle(dict(cmd="set_velocity", vx=0.0, vy=0.0, wz=0.0))
            if s.policy.behavior_mode is None:
                s._set_head_offset(self.head.tolist())
            s.tick()
            i += 1
            if i % DECIDE_EVERY == 0:
                self.late.append((s.sim_time + LOOK_LATE, self.look()))
            m = dict(jsonrpc="2.0", method="robot.state", params=self.state())
            for c in self.subs:
                self._tell(c, m)
            while self.late and self.late[0][0] <= s.sim_time:
                m = dict(jsonrpc="2.0", method="media.ballSeen", params=self.late.pop(0)[1])
                for c in self.eyes:
                    self._tell(c, m)
            time.sleep(max(0.0, w0 + (s.sim_time - t0) / speed - time.monotonic()))


if __name__ == "__main__":
    with quiet():
        duck = FakeDuck(int(sys.argv[1]))
    print(f"--robot {duck.dir}/robotd.sock --media {duck.dir}/media.sock", flush=True)
    with quiet():
        duck.run(float(sys.argv[2]) if len(sys.argv) > 2 else 1.0)
