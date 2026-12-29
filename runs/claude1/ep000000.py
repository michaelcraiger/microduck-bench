import math


def act(obs, mem):
    t = obs.get("time_s") or 0.0
    x = obs.get("x_m") or 0.0
    y = obs.get("y_m") or 0.0
    yaw = obs.get("yaw_rad") or 0.0

    def clip(v, lo, hi):
        return max(lo, min(hi, v))

    def wrap(a):
        return math.atan2(math.sin(a), math.cos(a))

    if "state" not in mem:
        mem.update(state="search", t0=t, side=0, bv=1.0, bw=1.0, hist=[],
                   turned=0.0, last_yaw=yaw, sdir=1.0, tries=0,
                   ball0=None, post_t=None, px=x, py=y, pt=t, v=0.0)

    # forward speed estimate from odometry
    dt = t - mem["pt"]
    if dt > 1e-3:
        vf = ((x - mem["px"]) * math.cos(yaw) + (y - mem["py"]) * math.sin(yaw)) / dt
        mem["v"] = 0.5 * mem["v"] + 0.5 * clip(vf, -0.4, 0.4)
    mem["px"], mem["py"], mem["pt"] = x, y, t
    dyaw = wrap(yaw - mem["last_yaw"])
    mem["last_yaw"] = yaw

    def go(state):
        mem["state"] = state
        mem["t0"] = t
        if state == "search":
            mem["turned"] = 0.0

    def out(vx=0.0, wz=0.0, head=0.0, kick=None):
        # raise commands if the gait is not responding to them
        mode = "v" if abs(vx) > 1e-6 else ("w" if abs(wz) > 0.3 else "0")
        h = mem["hist"]
        if h and h[-1][0] != mode:
            h = []
        h.append((mode, t, x, y, yaw))
        if t - h[0][1] >= 1.2:
            a = h[0]
            if mode == "v" and math.hypot(x - a[2], y - a[3]) < 0.03:
                mem["bv"] = min(2.5, mem["bv"] * 1.25)
                h = [h[-1]]
            elif mode == "w" and abs(wrap(yaw - a[4])) < 0.15:
                mem["bw"] = min(2.5, mem["bw"] * 1.25)
                h = [h[-1]]
            else:
                h = h[1:]
        mem["hist"] = h
        return {"vx": clip(vx * mem["bv"], -0.25, 0.25),
                "wz": clip(wz * mem["bw"], -1.5, 1.5),
                "head_down": clip(head, 0.0, 0.6),
                "kick": kick}

    if obs.get("kicking"):
        mem["post_t"] = None
        mem["hist"] = []
        return {"vx": 0.0, "wz": 0.0, "head_down": 0.0, "kick": None}

    f = obs.get("ball_forward_m")
    l = obs.get("ball_left_m")
    age = obs.get("ball_age_s")
    known = f is not None and l is not None
    if age is None:
        age = 0.0 if obs.get("ball_visible") else 99.0
    speed = obs.get("ball_speed_mps") or 0.0
    if age > 1.0:
        speed = 0.0

    OFF = 0.042
    d = bearing = err = 0.0
    look = 0.35
    bw_pos = None
    if known:
        d = math.hypot(f, l)
        bearing = math.atan2(l, f)
        bw_pos = (x + f * math.cos(yaw) - l * math.sin(yaw),
                  y + f * math.sin(yaw) + l * math.cos(yaw))
        if mem["side"] == 0 or d > 0.35:
            if mem["side"] == 0 or abs(l) > 0.04:
                mem["side"] = 1 if l >= 0 else -1
        err = wrap(bearing - mem["side"] * math.asin(min(0.95, OFF / max(d, 0.03))))
        look = clip(math.atan2(0.17, max(d, 0.05)) + 0.08, 0.15, 0.6)

    def turn_cmd(e, lo=0.6, hi=1.2):
        return math.copysign(clip(2.0 * abs(e), lo, hi), e)

    # ---------- after a kick ----------
    if mem["state"] == "post":
        if mem["post_t"] is None:
            mem["post_t"] = t
        el = t - mem["post_t"]
        if known and age < 0.4 and mem["ball0"] is not None:
            moved = math.hypot(bw_pos[0] - mem["ball0"][0],
                               bw_pos[1] - mem["ball0"][1])
            if moved > 0.42:
                go("done")
                return out()
        if el < 1.0:
            return out(head=0.15)
        if el < 2.0 or (speed > 0.05 and el < 5.0):
            return out(head=0.45 if age > 0.5 else look)
        mem["tries"] = 0
        if known and d < 0.25:
            go("back")
        elif known and age < 1.5:
            go("approach")
        else:
            go("search")

    if mem["state"] == "done":
        return out()

    # ---------- search ----------
    if mem["state"] == "search":
        if known and age < 0.45:
            mem["tries"] = 0
            go("approach")
        else:
            mem["turned"] += abs(dyaw)
            turns = mem["turned"] / (2 * math.pi)
            if turns > 2.2 or t - mem["t0"] > 26.0:
                go("wander")
            else:
                head = 0.32 if turns < 1.1 else 0.52
                return out(wz=1.0 * mem["sdir"], head=head)

    if mem["state"] == "wander":
        if known and age < 0.45:
            go("approach")
        elif t - mem["t0"] < 1.6:
            return out(vx=0.15, head=0.3)
        else:
            go("search")
            return out(wz=1.0 * mem["sdir"], head=0.32)

    if not known:
        go("search")
        return out(wz=1.0 * mem["sdir"], head=0.32)

    # ---------- back away from the ball ----------
    if mem["state"] == "back":
        if (d > 0.27 and t - mem["t0"] > 0.6) or t - mem["t0"] > 5.0:
            mem["tries"] = 0
            go("approach")
        else:
            w = clip(1.0 * bearing, -0.5, 0.5) if f > 0.03 else 0.0
            return out(vx=-0.14, wz=w, head=0.6)

    # ---------- stand still, check, kick ----------
    if mem["state"] == "settle":
        el = t - mem["t0"]
        if el < 1.0 or (abs(mem["v"]) > 0.03 and el < 2.0):
            return out()
        if speed > 0.04 and el < 4.0:
            return out()
        if 0.061 <= f <= 0.099 and 0.022 <= abs(l) <= 0.064:
            mem["ball0"] = bw_pos
            mem["post_t"] = None
            go("post")
            return out(kick="left" if l > 0 else "right")
        mem["tries"] += 1
        if f < 0.061 or mem["tries"] > 5:
            go("back")
            return out(vx=-0.14, head=0.6)
        if f > 0.099 and abs(err) < 0.25:
            go("approach")
        else:
            go("align")

    # ---------- fine turn next to the ball ----------
    if mem["state"] == "align":
        if abs(err) < 0.09 or t - mem["t0"] > 3.0:
            if f > 0.105:
                go("approach")
            else:
                go("settle")
                return out()
        elif f < 0.045:
            go("back")
            return out(vx=-0.14, head=0.6)
        else:
            return out(wz=turn_cmd(err, 0.5, 0.8), head=look)

    # ---------- approach ----------
    if d < 0.25:
        if age > 9.0:
            go("back")
            return out(vx=-0.14, head=0.6)
    elif age > 1.5 and abs(bearing) < 0.35:
        # should be in view but is not: pause and sweep the head
        if age > 5.0:
            mem["sdir"] = 1.0 if bearing >= 0 else -1.0
            go("search")
            return out(wz=1.0 * mem["sdir"], head=0.32)
        sweep = 0.18 * math.sin(2.5 * t)
        return out(head=look + sweep)
    elif age > 9.0:
        mem["sdir"] = 1.0 if bearing >= 0 else -1.0
        go("search")
        return out(wz=1.0 * mem["sdir"], head=0.32)

    if d < 0.16 and f < 0.05:
        go("back")
        return out(vx=-0.14, head=0.6)

    # close enough: stop, allowing for coasting
    if f - 0.25 * max(0.0, mem["v"]) <= 0.088 and d < 0.16:
        if abs(err) > 0.3:
            go("align")
            return out(wz=turn_cmd(err, 0.5, 0.8), head=look)
        go("settle")
        return out()

    limit = 0.5 if d > 0.35 else (0.3 if d > 0.18 else 0.22)
    if abs(err) > limit:
        return out(wz=turn_cmd(err), head=look)

    if d > 0.45:
        vx = 0.2
    elif d > 0.25:
        vx = 0.15
    else:
        vx = 0.11
    wz = clip(2.2 * err, -0.9, 0.9)
    if abs(err) > 0.06 and abs(wz) < 0.25:
        wz = math.copysign(0.25, err)
    return out(vx=vx, wz=wz, head=look)
