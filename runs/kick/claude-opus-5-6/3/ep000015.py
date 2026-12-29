import math


def act(obs, mem):
    # Versions 0 and 1 failed because the gait stalled with the head down and
    # because the raw ball estimate was trusted close to the ball, where the
    # beak hides part of it. Versions 2 to 4 kicked successfully every time, so
    # their approach and kick logic is kept unchanged:
    #  * own ball estimate in the odometry frame (median, outlier gate), frozen
    #    for the last 0.2 m; smoothed steering; limits on close-range states.
    # Changes: while searching, any glimpse of the ball sets the turn direction
    # (before, only a glimpse in the very first decision did), and reversing a
    # turn no longer counts as a stalled gait.
    OFF = 0.042
    F_STOP = 0.096
    D_COMMIT = 0.215
    t = obs["time_s"]
    x, y, yaw = obs["x_m"], obs["y_m"], obs["yaw_rad"]

    def clip(v, lo, hi):
        return max(lo, min(hi, v))

    def wrap(a):
        return math.atan2(math.sin(a), math.cos(a))

    def median(v):
        s = sorted(v)
        n = len(s)
        return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])

    last = mem.get("last")
    mem["last"] = (x, y, yaw)
    still = (last is not None
             and math.hypot(x - last[0], y - last[1]) < 0.005
             and abs(wrap(yaw - last[2])) < 0.03)

    def out(vx=0.0, wz=0.0, head=0.0, kick=None, vmax=0.30):
        if vx > 0.01:
            kind = "f"
        elif vx < -0.01:
            kind = "b"
        elif abs(wz) > 0.01:
            kind = "tl" if wz > 0 else "tr"
        else:
            kind = "s"
        if kind != mem.get("kind"):
            mem["kind"] = kind
            mem["ref"] = (t, x, y, yaw)
            mem["stall"] = 0
        rt, rx, ry, ryaw = mem["ref"]
        turn_kind = kind in ("tl", "tr")
        if kind != "s" and t - rt >= 0.9:
            moved = math.hypot(x - rx, y - ry)
            turned = abs(wrap(yaw - ryaw))
            if turn_kind:
                ok = turned >= 0.10
            else:
                ok = moved >= 0.018 or turned >= 0.20
            mem["stall"] = 0 if ok else mem.get("stall", 0) + 1
            mem["ref"] = (t, x, y, yaw)
        s = mem.get("stall", 0)
        if s > 0:
            head = 0.0
            if kind == "f":
                vx = min(vmax, 0.25 if s == 1 else 0.30)
                if s >= 2 and s % 2 == 0:
                    wz = 1.5 if wz >= 0 else -1.5
            elif kind == "b":
                vx = -0.30
                if s >= 2 and s % 2 == 0:
                    wz = 1.5
            elif turn_kind:
                wz = 1.5 if wz >= 0 else -1.5
                if s >= 2:
                    vx = 0.05
        return {"vx": clip(vx, -0.3, 0.3), "wz": clip(wz, -1.5, 1.5),
                "head_down": clip(head, 0.0, 0.6), "kick": kick}

    def clear_track():
        mem["pts"] = []
        mem["rej"] = []
        mem["est"] = None
        mem["commit"] = None
        mem["settle"] = None
        mem["fails"] = 0
        mem["fine"] = None
        mem["turning"] = False
        mem["errs"] = []

    def start_back():
        mem["back"] = t
        mem["settle"] = None
        mem["fine"] = None
        mem["turning"] = False
        return out(vx=-0.20)

    if "pts" not in mem:
        clear_track()

    if obs.get("kicking"):
        return out()

    # First call after a kick: step back, then look for the ball ahead
    if mem.get("kicked"):
        mem["kicked"] = False
        clear_track()
        mem["back"] = None
        mem["side"] = None
        mem["hint"] = (x + 0.40 * math.cos(yaw), y + 0.40 * math.sin(yaw))
        mem["search_t"] = None
        mem["post"] = t

    if mem.get("post") is not None:
        el = t - mem["post"]
        if el < 0.6:
            return out()
        if el < 3.0:
            return out(vx=-0.20, head=0.40)
        mem["post"] = None

    # ---------- back away for a new approach ----------
    if mem.get("back") is not None:
        est = mem.get("est")
        dist = math.hypot(est[0] - x, est[1] - y) if est else 0.0
        el = t - mem["back"]
        if el > 6.0 or (est and dist > 0.30) or (not est and el > 2.5):
            mem["back"] = None
            mem["hint"] = est
            mem["search_t"] = None
            clear_track()
        else:
            return out(vx=-0.20, head=0.0 if dist < 0.18 else 0.40)

    # ---------- ball estimate in the odometry frame ----------
    f0, l0, age = obs["ball_forward_m"], obs["ball_left_m"], obs["ball_age_s"]
    if (mem.get("commit") is None and obs["ball_visible"]
            and f0 is not None and l0 is not None
            and (age is None or age < 0.15)
            and math.hypot(f0, l0) < 1.25):
        c, s = math.cos(yaw), math.sin(yaw)
        p = (x + f0 * c - l0 * s, y + f0 * s + l0 * c, t)
        est = mem.get("est")
        good = True
        if est is not None and len(mem["pts"]) >= 4:
            de = math.hypot(est[0] - x, est[1] - y)
            if de < 0.40:
                gap = math.hypot(p[0] - est[0], p[1] - est[1])
                good = gap < max(0.06, 0.22 * de)
        if good:
            mem["pts"] = (mem["pts"] + [p])[-5:]
            mem["rej"] = []
        else:
            mem["rej"] = (mem["rej"] + [p])[-6:]
            r = mem["rej"]
            if len(r) >= 6:
                mx = median([q[0] for q in r])
                my = median([q[1] for q in r])
                if max(math.hypot(q[0] - mx, q[1] - my) for q in r) < 0.08:
                    mem["pts"] = r[-5:]
                    mem["rej"] = []
        if len(mem["pts"]) >= 3:
            mem["est"] = (median([q[0] for q in mem["pts"]]),
                          median([q[1] for q in mem["pts"]]))

    # Forget old sightings unless already committed to the last steps
    if mem.get("commit") is None and mem["pts"]:
        if t - mem["pts"][-1][2] > 2.4:
            mem["hint"] = mem.get("est") or mem["pts"][-1][:2]
            mem["search_t"] = None
            clear_track()

    # ---------- search ----------
    est = mem.get("est")
    if est is None:
        if mem.get("search_t") is None:
            mem["search_t"] = t
            mem["sdir"] = 1.0
            h = mem.get("hint")
            if h is not None:
                b = wrap(math.atan2(h[1] - y, h[0] - x) - yaw)
                mem["sdir"] = 1.0 if b >= 0 else -1.0
            elif obs["ball_visible"] and l0 is not None and l0 < 0:
                mem["sdir"] = -1.0
        # Even a badly ranged glimpse tells on which side the ball is
        if obs["ball_visible"] and f0 is not None and l0 is not None:
            b = math.atan2(l0, f0)
            if abs(b) > 0.15:
                mem["sdir"] = 1.0 if b > 0 else -1.0
        el = t - mem["search_t"]
        if mem.get("hint") is not None:
            if el < 1.4:
                return out(head=0.50 if el < 0.7 else 0.30)
            el -= 1.4
        phase = int(el / 9.5) % 3
        return out(wz=1.5 * mem["sdir"], head=(0.30, 0.48, 0.15)[phase])
    mem["search_t"] = None

    # Ball position relative to the robot now
    dx, dy = est[0] - x, est[1] - y
    f = dx * math.cos(yaw) + dy * math.sin(yaw)
    l = -dx * math.sin(yaw) + dy * math.cos(yaw)
    d = math.hypot(f, l)
    bearing = math.atan2(l, f)

    if mem.get("commit") is None and d < D_COMMIT:
        mem["commit"] = t
    committed = mem.get("commit") is not None

    # ---------- choose the foot ----------
    if mem.get("side") is None:
        mem["side"] = 1.0 if l >= 0 else -1.0
    elif not committed and d > 0.25 and abs(l) > 0.03 and abs(bearing) < 0.6:
        mem["side"] = 1.0 if l > 0 else -1.0
    side = mem["side"]
    sl = side * l

    # Heading error such that walking straight leaves the ball at side * OFF
    err = wrap(bearing - side * math.asin(clip(OFF / max(d, 0.045), 0.0, 1.0)))
    mem["errs"] = (mem["errs"] + [err])[-3:]
    serr = sum(mem["errs"]) / len(mem["errs"])

    # ---------- standing in front of the ball ----------
    if mem.get("settle") is not None:
        el = t - mem["settle"]
        if el < 1.0:
            return out()
        if 0.058 <= f <= 0.102 and 0.021 <= abs(l) <= 0.064:
            hd = obs.get("head_down")
            level = hd is None or hd < 0.08
            if (level and still) or el > 2.6:
                mem["kicked"] = True
                mem["settle"] = None
                return out(kick="left" if l > 0 else "right")
            return out()
        mem["settle"] = None
        mem["fails"] = mem.get("fails", 0) + 1
        if f < 0.058 or mem["fails"] >= 3:
            return start_back()

    # ---------- last steps, relying on odometry ----------
    if committed:
        if t - mem["commit"] > 14.0 or f < 0.045 or d < 0.060:
            return start_back()

        # small turn in place to correct the sideways position
        if mem.get("fine") is not None:
            if 0.030 <= sl <= 0.055:
                mem["fine"] = None
                mem["errs"] = []
                if f <= 0.102:
                    mem["settle"] = t
                return out()
            if t - mem["fine"] > 3.5:
                return start_back()
            return out(wz=math.copysign(1.5, err))

        if f <= F_STOP:
            if 0.023 <= sl <= 0.062:
                mem["settle"] = t
                return out()
            mem["fine"] = t
            return out(wz=math.copysign(1.5, err))

        if f <= 0.130:
            if 0.018 <= sl <= 0.066:
                return out(vx=0.14, vmax=0.20)
            mem["fine"] = t
            return out(wz=math.copysign(1.5, err))

    # ---------- head tilt ----------
    if committed:
        head = 0.0
    else:
        head = clip(math.atan2(0.17, d) + 0.06, 0.15, 0.50)
        if mem["pts"] and t - mem["pts"][-1][2] > 0.9:
            head = 0.50 if int(t / 0.6) % 2 else 0.25

    # ---------- turn in place toward the ball ----------
    start_lim = 0.30 if d < 0.34 else 0.50
    stop_lim = 0.10 if d < 0.34 else 0.22
    if mem.get("turning"):
        if (abs(err) < stop_lim
                or err * mem.get("turn_sign", 1.0) < 0):
            mem["turning"] = False
            mem["errs"] = [err]
            serr = err
    elif abs(serr) > start_lim and abs(err) > start_lim:
        mem["turning"] = True
        mem["turn_sign"] = 1.0 if err > 0 else -1.0
    if mem.get("turning"):
        return out(wz=(1.5 if abs(err) > 0.4 else 1.3) * mem["turn_sign"],
                   head=head)

    # ---------- walk; turn commands below about 0.6 are ignored ----------
    if abs(serr) > 0.06:
        wz = clip(1.6 * serr + math.copysign(0.60, serr), -1.2, 1.2)
    else:
        wz = 0.0
    if d > 0.42:
        v = 0.20
    elif d > 0.23:
        v = 0.16
    else:
        v = 0.14
    return out(vx=v, wz=wz, head=head, vmax=0.30 if d > 0.20 else 0.22)
