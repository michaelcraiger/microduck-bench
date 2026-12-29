import math

# Diagnosis of version 0: the gait has a "standing" attractor. From standstill,
# vx up to 0.25 with a small wz does nothing, and a walking robot freezes when
# vx drops to about 0.11. A wz of 1.5 does break it loose. So this version:
#  - never sends weak walking commands, and uses strong "breakout" commands
#    (full vx, then added alternating full wz) whenever the robot is stalled
#  - stops only when the ball is in kicking range, and kicks from odometry,
#    since the beak hides the ball closer than about 0.14 m


def act(obs, mem):
    t = obs.get("time_s") or 0.0
    x = obs.get("x_m") or 0.0
    y = obs.get("y_m") or 0.0
    yaw = obs.get("yaw_rad") or 0.0
    OFF = 0.042

    def clip(v, lo, hi):
        return max(lo, min(hi, v))

    def wrap(a):
        return math.atan2(math.sin(a), math.cos(a))

    if "state" not in mem:
        mem.update(state="search", t0=t, side=0, hist=[], stalled=True,
                   bst=None, bmode=None, bsign=1.0, turned=0.0,
                   last_yaw=yaw, sdir=1.0, tries=0, ball0=None,
                   post_t=None, turning=False)

    if obs.get("kicking"):
        mem["hist"] = []
        mem["stalled"] = True
        mem["bst"] = None
        mem["post_t"] = None
        mem["last_yaw"] = yaw
        return {"vx": 0.0, "wz": 0.0, "head_down": 0.0, "kick": None}

    # ---------- is the robot really moving? ----------
    h = [s for s in mem["hist"] if t - s[0] <= 0.65]
    h.append((t, x, y, yaw))
    mem["hist"] = h
    span = t - h[0][0]
    v = 0.0
    if span >= 0.35:
        dx, dy = x - h[0][1], y - h[0][2]
        v = clip((dx * math.cos(yaw) + dy * math.sin(yaw)) / span, -0.4, 0.4)
        mem["stalled"] = (math.hypot(dx, dy) < 0.015 and
                          abs(wrap(yaw - h[0][3])) < 0.08)
    stalled = mem["stalled"]
    dyaw = wrap(yaw - mem["last_yaw"])
    mem["last_yaw"] = yaw

    def go(state):
        mem["state"] = state
        mem["t0"] = t
        mem["turning"] = False
        if state == "search":
            mem["turned"] = 0.0

    def stop(head=0.0, kick=None):
        mem["bst"] = None
        mem["bmode"] = None
        return {"vx": 0.0, "wz": 0.0, "head_down": clip(head, 0.0, 0.6),
                "kick": kick}

    def move(vx, wz, head, near=False):
        mode = "f" if vx > 0 else ("b" if vx < 0 else "t")
        if not stalled:
            mem["bst"] = None
        else:
            if mem["bst"] is None or mem["bmode"] != mode:
                mem["bst"] = t
                mem["bsign"] = 1.0 if wz >= 0 else -1.0
            el = t - mem["bst"]
            if mode == "t":
                wz = math.copysign(1.5, wz)
                if el > 3.0 and not near:
                    vx = 0.2
            else:
                vx = math.copysign(0.3, vx)
                if el > 1.0:
                    k = int((el - 1.0) / 1.0)
                    wz = 1.5 * mem["bsign"] * (1.0 if k % 2 == 0 else -1.0)
        mem["bmode"] = mode
        return {"vx": clip(vx, -0.3, 0.3), "wz": clip(wz, -1.5, 1.5),
                "head_down": clip(head, 0.0, 0.6), "kick": None}

    # ---------- ball geometry ----------
    f = obs.get("ball_forward_m")
    l = obs.get("ball_left_m")
    age = obs.get("ball_age_s")
    known = f is not None and l is not None
    if age is None:
        age = 0.0 if obs.get("ball_visible") else 99.0
    speed = obs.get("ball_speed_mps") or 0.0
    if age > 0.6:
        speed = 0.0

    d = bearing = err = fopt = 0.0
    look = 0.35
    bpos = None
    if known:
        d = math.hypot(f, l)
        bearing = math.atan2(l, f)
        bpos = (x + f * math.cos(yaw) - l * math.sin(yaw),
                y + f * math.sin(yaw) + l * math.cos(yaw))
        if mem["side"] == 0 or (d > 0.2 and abs(l) > 0.03):
            mem["side"] = 1 if l >= 0 else -1
        # heading error that would leave the ball OFF to the side of the trunk
        err = wrap(bearing -
                   mem["side"] * math.asin(min(0.95, OFF / max(d, 0.03))))
        # forward distance once that heading error is removed
        fopt = math.sqrt(max(0.0, d * d - OFF * OFF))
        look = clip(math.atan2(0.17, max(d, 0.05)) + 0.08, 0.15, 0.6)

    def in_window():
        return 0.058 <= f <= 0.103 and 0.021 <= abs(l) <= 0.064

    def turn(e, head, near=False):
        return move(0.0, math.copysign(clip(2.5 * abs(e), 1.0, 1.5), e),
                    head, near)

    def do_kick():
        side = "left" if l > 0 else "right"
        mem["ball0"] = bpos
        mem["post_t"] = None
        go("post")
        return stop(kick=side)

    # ---------- after a kick ----------
    if mem["state"] == "post":
        if mem["post_t"] is None:
            mem["post_t"] = t
        el = t - mem["post_t"]
        if known and age < 0.4 and mem["ball0"] is not None:
            if math.hypot(bpos[0] - mem["ball0"][0],
                          bpos[1] - mem["ball0"][1]) > 0.45:
                go("done")
                return stop()
        if el < 1.4:
            return stop(head=0.25 if el < 0.7 else 0.45)
        mem["tries"] = 0
        if known and age < 1.0 and d > 0.14:
            go("approach")
        elif known and d < 0.22:
            go("back")
        else:
            go("search")

    if mem["state"] == "done":
        return stop()

    # ---------- search ----------
    if mem["state"] == "search":
        if known and age < 0.45:
            mem["tries"] = 0
            go("approach")
        else:
            mem["turned"] += abs(dyaw)
            turns = mem["turned"] / (2 * math.pi)
            if turns > 2.1 or t - mem["t0"] > 25.0:
                go("wander")
            else:
                head = 0.32 if turns < 1.1 else 0.5
                return move(0.0, 1.5 * mem["sdir"], head)

    if mem["state"] == "wander":
        if known and age < 0.45:
            go("approach")
        elif t - mem["t0"] < 2.5:
            return move(0.25, 0.0, 0.3)
        else:
            go("search")
            return move(0.0, 1.5 * mem["sdir"], 0.32)

    if not known:
        go("search")
        return move(0.0, 1.5 * mem["sdir"], 0.32)

    # ---------- back away from the ball ----------
    if mem["state"] == "back":
        el = t - mem["t0"]
        if (d > 0.2 and age < 0.5) or d > 0.3 or el > 7.0:
            mem["tries"] = 0
            if age < 1.5 or d < 0.2:
                go("approach")
            else:
                mem["sdir"] = 1.0 if bearing >= 0 else -1.0
                go("search")
                return move(0.0, 1.5 * mem["sdir"], 0.45)
        else:
            return move(-0.25, 0.0, 0.55, True)

    # ---------- fine turn next to the ball ----------
    if mem["state"] == "align":
        if abs(err) < 0.12 or t - mem["t0"] > 4.0:
            go("settle")
            return stop()
        return turn(err, 0.2, True)

    # ---------- stand still, check, kick ----------
    if mem["state"] == "settle":
        el = t - mem["t0"]
        if el < 0.8 or (not stalled and el < 2.0):
            return stop()
        if speed > 0.04 and el < 4.0:
            return stop()
        if in_window():
            return do_kick()
        mem["tries"] += 1
        if (mem["tries"] >= 3 and 0.045 <= f <= 0.12 and
                0.012 <= abs(l) <= 0.075):
            return do_kick()
        if abs(l) >= 0.02:
            mem["side"] = 1 if l > 0 else -1
            err = wrap(bearing -
                       mem["side"] * math.asin(min(0.95, OFF / max(d, 0.03))))
        if fopt < 0.055 or mem["tries"] > 6:
            go("back")
            return move(-0.25, 0.0, 0.55, True)
        if fopt > 0.1:
            go("approach")
        elif abs(err) > 0.15:
            go("align")
            return turn(err, 0.2, True)
        else:
            return do_kick()

    # ---------- approach ----------
    if d < 0.2:
        if age > 14.0:
            go("back")
            return move(-0.25, 0.0, 0.55, True)
    elif age > 1.5 and abs(bearing) < 0.35:
        # should be in view but is not: pause, sweep the head, then search
        if age > 4.0:
            mem["sdir"] = 1.0 if bearing >= 0 else -1.0
            go("search")
            return move(0.0, 1.5 * mem["sdir"], 0.32)
        return stop(head=look + 0.18 * math.sin(2.5 * t))
    elif age > 8.0:
        mem["sdir"] = 1.0 if bearing >= 0 else -1.0
        go("search")
        return move(0.0, 1.5 * mem["sdir"], 0.32)

    # in range (allowing for coasting), or stalled at a kickable spot
    if fopt - 0.2 * max(0.0, v) <= 0.088 or (stalled and in_window()):
        go("settle")
        return stop()

    near = d < 0.25
    head = look
    if d < 0.13:
        head = 0.2  # the beak hides the ball here, start levelling the head

    # turn in place for large errors, with hysteresis
    limit = 0.5 if d > 0.3 else 0.35
    if mem["turning"]:
        if abs(err) < 0.2:
            mem["turning"] = False
    elif abs(err) > limit:
        mem["turning"] = True
    if mem["turning"]:
        return turn(err, head, near)

    vx = 0.25 if d > 0.25 else 0.2
    wz = clip(3.0 * err, -1.0, 1.0)
    if abs(err) > 0.06 and abs(wz) < 0.35:
        wz = math.copysign(0.35, err)
    return move(vx, wz, head, near)
