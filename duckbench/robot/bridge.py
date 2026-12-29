"""Run a find-and-kick controller on a Microduck, through the duck's own software.

    bridge.py <controller.py> [--robot SOCK] [--media SOCK] [--seconds 60] [--dry-run]

The controller is the `act(obs, mem)` file Claude wrote. This program feeds it what the
duck senses (robotd's state stream, mediad's ball detector) and sends back walk, head and
kick requests. Standard library only. It never powers the motors or stands the duck up: do
that first. It stops the duck on a fall, on lost data, on Ctrl-C and at the time limit.

NOT READY FOR A REAL DUCK. Claude's controller ignores ball sightings older than 0.1 s, and by the time this program
decides they are usually 0.14-0.2 s old. Against the stand-in duck at real speed it therefore walked for 60 s without
trying a kick. The safety stops do work at real speed.

On the duck the sockets are the defaults. From a laptop, forward them over ssh:
    ssh -L /tmp/robotd.sock:/run/robotd.sock -L /tmp/media.sock:/run/mediad/media.sock <duck>
"""

import argparse
import collections
import json
import math
import socket
import sys
import threading
import time

BALL_R = 0.035  # m; the duck's own [soccer] ball_radius_m default
DECIDE_S, RESEND_S = 0.2, 0.1  # 5 Hz decisions as in training; robotd drops a walk older than 0.5 s
KICK_S = 3.0  # the controllers were trained with act() deaf for 3 s after a kick
LOST_S = 0.5  # no robot state for this long (real time): stop


def rotate(q, v):
    w, x, y, z = q
    tx, ty, tz = 2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])
    return (v[0] + w * tx + y * tz - z * ty, v[1] + w * ty + z * tx - x * tz, v[2] + w * tz + x * ty - y * tx)


def ball_on_floor(ray, state, max_range=3.0):
    """Camera ray [x, y, 1] -> ball centre in the odometry frame. Same maths as robotd's laser::project."""
    cam, att, odom = state["frames"]["camera"], state["imu"]["quat"], state["odom"]["position"]
    d = rotate(att, rotate(cam["quat"], (ray[0], ray[1], 1.0)))
    o = [a + b for a, b in zip(odom, rotate(att, cam["pos"]))]
    drop = BALL_R - o[2]
    if d[2] > -1e-3 or drop >= 0:
        return None
    k = drop / d[2]
    at = (o[0] + k * d[0], o[1] + k * d[1])
    return at if math.hypot(at[0] - odom[0], at[1] - odom[1]) <= max_range else None


class Link:
    """One JSON-lines socket; `on` gets every notification."""

    def __init__(self, path, on):
        self.s = socket.socket(socket.AF_UNIX)
        self.s.connect(path)
        self.lock, self.on, self.alive, self.n = threading.Lock(), on, True, 0
        self.answers = {}
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        try:
            for line in self.s.makefile("r"):
                m = json.loads(line)
                if "method" in m:
                    self.on(m["method"], m.get("params") or {})
                elif "id" in m:
                    self.answers[m["id"]] = m
        except (OSError, ValueError) as e:
            print("connection:", e, file=sys.stderr)
        self.alive = False

    def send(self, method, params=None, ask=False):
        m = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            m["params"] = params
        with self.lock:
            if ask:
                self.n += 1
                m["id"] = self.n
            self.s.sendall((json.dumps(m) + "\n").encode())
        return m.get("id")

    def call(self, method, params=None, wait=2.0):
        i, end = self.send(method, params, ask=True), time.monotonic() + wait
        while i not in self.answers:
            if time.monotonic() > end or not self.alive:
                raise RuntimeError(f"{method}: no answer")
            time.sleep(0.002)
        a = self.answers.pop(i)
        if a.get("error"):
            raise RuntimeError(f"{method}: {a['error'].get('message', a['error'])}")
        return a.get("result")


class Bridge:
    def __init__(self, act, robot_sock, media_sock, dry=False, log=print):
        self.act, self.dry, self.log = act, dry, log
        self.state, self.state_at, self.ball, self.ball_t, self.visible = None, 0.0, None, None, False
        self.track, self.kick_until = collections.deque(), -1.0
        self.robot = Link(robot_sock, self._on_state)
        self.robot.call("robot.subscribe", {"hz": 50})
        self.media = Link(media_sock, self._on_ball)
        self.media.send("media.ball", {}, ask=True)

    def _on_state(self, method, p):
        if method == "robot.state":
            self.state, self.state_at = p, time.monotonic()

    def _on_ball(self, method, p):
        s = self.state
        if method != "media.ballSeen" or s is None:
            return
        at = ball_on_floor(p["ray"], s) if p.get("seen") and p.get("ray") else None
        self.visible = at is not None
        if at:
            self.ball, self.ball_t = at, s["t"]
            self.track.append((s["t"], *at))
            while s["t"] - self.track[0][0] > 0.6:
                self.track.popleft()

    def observe(self, s, t0, head):
        x, y, yaw, t = *s["odom"]["position"][:2], s["odom"]["yaw"], s["t"]
        f = l = age = speed = None
        if self.ball:
            dx, dy = self.ball[0] - x, self.ball[1] - y
            f, l = math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy
            age = t - self.ball_t
            t1, x1, y1 = self.track[0]
            if self.ball_t - t1 >= 0.25:
                speed = math.hypot(self.ball[0] - x1, self.ball[1] - y1) / (self.ball_t - t1)
        return dict(
            ball_visible=self.visible and age is not None and age < 0.5,
            ball_forward_m=f,
            ball_left_m=l,
            ball_age_s=age,
            ball_speed_mps=speed,
            kicking=t < self.kick_until,
            head_down=head,
            x_m=x,
            y_m=y,
            yaw_rad=yaw,
            time_s=t - t0,
        )

    def stop(self):
        if self.dry or not self.robot.alive:
            return
        try:
            self.robot.send("robot.move", {"vx": 0.0, "vy": 0.0, "vyaw": 0.0})
            self.robot.call("robot.stop")
        except (OSError, RuntimeError) as e:
            self.log("stop:", e)

    def run(self, seconds):
        """Drive until the time limit or a safety stop; returns why it ended."""
        end = time.monotonic() + 3
        while self.state is None:
            if time.monotonic() > end:
                return "no robot state"
            time.sleep(0.01)
        if self.state["policy"] not in ("walk", "stand"):
            return f"the duck is not standing under its own policy ({self.state['policy']!r}): enable it first"
        t0 = decided = sent = self.state["t"]
        decided -= 1
        mem, head, move = {}, 0.0, (0.0, 0.0)
        try:
            while True:
                s = self.state
                t = s["t"]
                if time.monotonic() - self.state_at > LOST_S or not self.robot.alive:
                    return "lost the robot's state"
                if not self.media.alive:
                    return "lost the camera's ball detector"
                if s["safety"]["fallen"] or s["safety"]["limp"]:
                    return "fell"
                if t - t0 > seconds:
                    return "time limit"
                if t - decided >= DECIDE_S - 1e-6:
                    decided = t
                    a = self.act(self.observe(s, t0, head), mem) or {}
                    if t < self.kick_until:
                        continue  # mid-kick it watches but is not obeyed, as in training
                    head = min(0.6, max(0.0, float(a.get("head_down") or 0)))
                    move = (min(0.3, max(-0.3, float(a.get("vx") or 0))), min(1.5, max(-1.5, float(a.get("wz") or 0))))
                    kick = a.get("kick")
                    sent = -1
                    if kick in ("left", "right"):
                        move = (0.0, 0.0)
                        self._send(move, head)
                        try:
                            if not self.dry:
                                self.robot.call("robot.do", {"skill": f"kick_{kick}"})
                            self.kick_until = t + KICK_S
                            self.log(f"{t - t0:.1f} s  kick {kick}")
                        except RuntimeError as e:
                            self.log(f"{t - t0:.1f} s  kick refused: {e}")
                if t - sent >= RESEND_S:
                    sent = t
                    self._send(move, head)
                time.sleep(0.002)
        except KeyboardInterrupt:
            return "stopped by you"
        finally:
            self.stop()

    def _send(self, move, head):
        if self.dry:
            return
        self.robot.send("robot.move", {"vx": move[0], "vy": 0.0, "vyaw": move[1]})
        self.robot.send("robot.head", {"neck_pitch": 0.0, "head_pitch": head, "head_yaw": 0.0, "head_roll": 0.0})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("controller")
    ap.add_argument("--robot", default="/run/robotd.sock")
    ap.add_argument("--media", default="/run/mediad/media.sock")
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--dry-run", action="store_true", help="sense and decide, but send nothing")
    a = ap.parse_args()
    ns = {}
    exec(compile(open(a.controller).read(), a.controller, "exec"), ns)  # your own file: read it before running it
    print("ended:", Bridge(ns["act"], a.robot, a.media, a.dry_run).run(a.seconds))
