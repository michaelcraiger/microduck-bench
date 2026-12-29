import math

# Why version 0 failed: every attempt froze at about 0.21 m from the ball, exactly
# when the head reached 0.60 rad. Even vx=0.23 gave no motion there, while the same
# speed worked with the head at 0.2-0.5. So the walk most likely stalls with the head
# fully down. Now: never walk with the head fully down. Stop at about 0.28 m, look
# down for a fresh fix, then walk the last part with a level head on odometry.
# Turn commands below about 1.0 (in place) or 0.4 (walking) also did very little.


def act(obs, mem):
    OFF = 0.042          # desired sideways ball offset at the kick
    F_GOAL = 0.081       # desired forward ball distance at the kick
    WALK_HEAD = 0.45     # never walk with the head lower than this
    t = obs["time_s"]
    x, y, yaw = obs["x_m"], obs["y_m"], obs["yaw_rad"]

    def clamp(v, lo, hi):
        return max(lo, min(hi, v))

    def wrap(a):
        return math.atan2(math.sin(a), math.cos(a))

    if "mode" not in mem:
        mem.update(mode="go", side=0, bv=0.0, bw=0.0, sv=0, sw=0,
                   cv=0.0, cw=0.0, last=None, v=0.0, w=0.0,
                   search_t=None, sdir=1.0, t0=0.0, back_to=0.24,
                   fails=0, turning=False, kicked=False, checked=False,
                   coast=0.02, stop_f=None, level_until=-1.0)

    # ---------- measured motion (smoothed odometry) ----------
    if mem["last"] is not None:
        lt, lx, ly, lyaw = mem["last"]
        dt = t - lt
        if 0.01 < dt < 1.0:
            vi = ((x - lx) * math.cos(yaw) + (y - ly) * math.sin(yaw)) / dt
            wi = wrap(yaw - lyaw) / dt
            mem["v"] = 0.5 * mem["v"] + 0.5 * vi
            mem["w"] = 0.5 * mem["w"] + 0.5 * wi
        elif dt >= 1.0:
            mem["v"] = mem["w"] = 0.0
    mem["last"] = (t, x, y, yaw)
    v, w = mem["v"], mem["w"]

    # ---------- raise commands that turn out to do nothing ----------
    if abs(mem["cv"]) > 0.01:
        if v * (1 if mem["cv"] > 0 else -1) < 0.02:
            mem["sv"] += 1
            if mem["sv"] >= 5:
                mem["bv"] = min(0.15, mem["bv"] + 0.02)
                mem["level_until"] = t + 2.0
        else:
            mem["sv"] = 0
            if abs(v) > 0.11:
                mem["bv"] = max(0.0, mem["bv"] - 0.02)
    else:
        mem["sv"] = 0
    if abs(mem["cw"]) > 0.3 and abs(mem["cv"]) < 0.01:
        if w * (1 if mem["cw"] > 0 else -1) < 0.15:
            mem["sw"] += 1
            if mem["sw"] >= 4:
                mem["bw"] = min(0.5, mem["bw"] + 0.1)
        else:
            mem["sw"] = 0
            if abs(w) > 0.6:
                mem["bw"] = max(0.0, mem["bw"] - 0.1)
    else:
        mem["sw"] = 0

    def out(vx, wz, head, kick=None):
        if vx > 0.01:
            vx += mem["bv"]
        elif vx < -0.01:
            vx -= mem["bv"]
        elif wz > 0.01:
            wz += mem["bw"]
        elif wz < -0.01:
            wz -= mem["bw"]
        vx = clamp(vx, -0.3, 0.3)
        wz = clamp(wz, -1.5, 1.5)
        if abs(vx) > 0.01 or abs(wz) > 0.01:
            head = min(head, WALK_HEAD)
            if t < mem["level_until"] and abs(vx) > 0.01:
                head = 0.0
        mem["cv"], mem["cw"] = vx, wz
        return {"vx": vx, "wz": wz,
                "head_down": clamp(head, 0.0, 0.6), "kick": kick}

    def set_mode(m):
        mem["mode"] = m
        mem["t0"] = t
        mem["turning"] = False

    def back_up(dist):
        set_mode("back")
        mem["back_to"] = dist
        return out(-0.17, 0.0, 0.0)

    if obs["kicking"]:
        return out(0.0, 0.0, 0.0)

    if mem["kicked"]:
        # in control again after a kick: step back and look for the ball
        mem["kicked"] = False
        mem["fails"] = 0
        mem["side"] = 0
        mem["checked"] = False
        set_mode("look")

    f, l = obs["ball_forward_m"], obs["ball_left_m"]
    age = obs["ball_age_s"]
    vis = obs["ball_visible"]
    known = f is not None and l is not None
    if age is None:
        age = 0.0
    d = math.hypot(f, l) if known else None

    # ---------- backing up ----------
    if mem["mode"] == "back":
        el = t - mem["t0"]
        if el > 5.0 or (el > 0.6 and known and d > mem["back_to"]):
            set_mode("look")
        else:
            return out(-0.17, 0.0, 0.0)

    # ---------- stand still with the head down for a fresh sighting ----------
    if mem["mode"] == "look":
        el = t - mem["t0"]
        if vis and el > 0.7:
            set_mode("go")
            mem["checked"] = True
        elif el > 2.0:
            if known and age < 6.0:
                set_mode("go")
                mem["checked"] = True
            elif known and d < 0.18 and mem["fails"] < 3:
                mem["fails"] += 1
                return back_up(0.25)
            else:
                set_mode("search")
                mem["search_t"] = None
        else:
            return out(0.0, 0.0, 0.6 if el < 1.3 else 0.4)

    # ---------- search ----------
    if mem["mode"] == "go":
        if not known or age > (3.0 if d > 0.32 else 14.0):
            set_mode("search")
            mem["search_t"] = None

    if mem["mode"] == "search":
        if vis and known:
            set_mode("go")
            mem["side"] = 0
            mem["checked"] = False
        else:
            if mem["search_t"] is None:
                mem["search_t"] = t
                mem["sdir"] = -1.0 if (known and l < 0) else 1.0
            k = int((t - mem["search_t"]) / 11.0) % 3
            return out(0.0, 1.5 * mem["sdir"], (0.35, 0.45, 0.2)[k])

    # ---------- geometry ----------
    if mem["side"] == 0 or (d > 0.35 and abs(l) > 0.06):
        mem["side"] = 1 if l >= 0 else -1
    if d > 0.38:
        mem["checked"] = False
    s = mem["side"]
    bearing = math.atan2(l, f)
    want = s * math.asin(clamp(OFF / max(d, 0.05), 0.0, 0.8))
    err = wrap(bearing - want)

    # ---------- settle, check, kick ----------
    if mem["mode"] == "settle":
        el = t - mem["t0"]
        if el < 1.0 or (abs(v) > 0.03 and el < 2.0):
            return out(0.0, 0.0, 0.0)
        sp = obs["ball_speed_mps"]
        if sp is not None and sp > 0.04 and age < 1.0 and el < 3.5:
            return out(0.0, 0.0, 0.0)
        if mem["stop_f"] is not None:
            # learn how far the robot travels after a stop command
            c = clamp(mem["stop_f"] - f, 0.0, 0.05)
            mem["coast"] = 0.5 * mem["coast"] + 0.5 * c
            mem["stop_f"] = None
        m = 0.006 if (t > 45.0 or mem["fails"] >= 3) else 0.0
        ok_f = 0.060 - m <= f <= 0.100 + m
        ok_l = 0.021 - m <= abs(l) <= 0.064 + m
        if ok_f and ok_l:
            mem["kicked"] = True
            set_mode("go")
            return out(0.0, 0.0, 0.0, "left" if l > 0 else "right")
        mem["fails"] += 1
        if f <= 0.100 + m:
            return back_up(0.24)
        set_mode("go")

    # ---------- fresh look before the blind last part ----------
    if d < 0.29 and not mem["checked"]:
        set_mode("look")
        return out(0.0, 0.0, 0.6)

    # ---------- approach ----------
    near = d < 0.30
    if near:
        head = 0.0
    else:
        head = clamp(math.atan2(0.18, d) + 0.03, 0.15, WALK_HEAD)
        if not vis and age > 1.0:
            head = clamp(head + (0.12 if int(t / 0.8) % 2 else -0.15),
                         0.0, WALK_HEAD)

    if d < 0.17 and (f < 0.055 or abs(err) > 0.8):
        return back_up(0.24)

    enter = 0.35 if near else 0.50
    leave = 0.10 if near else 0.18
    if mem["turning"]:
        # allow for the turn that continues after the command changes
        e = err - 0.3 * w
        if abs(err) < leave or e * err <= 0:
            mem["turning"] = False
    elif abs(err) > enter:
        mem["turning"] = True

    if mem["turning"]:
        mag = clamp(0.9 + 0.7 * abs(err), 1.0, 1.5)
        return out(0.0, mag if err > 0 else -mag, head)

    # stop so that the coasting ends at the kicking distance
    if f - mem["coast"] - 0.1 * max(v, 0.0) <= F_GOAL:
        set_mode("settle")
        mem["stop_f"] = f if v > 0.03 else None
        return out(0.0, 0.0, 0.0)

    if d > 0.45:
        vx = 0.22
    elif d > 0.30:
        vx = 0.18
    else:
        vx = 0.15

    # weak steering commands are ignored by the gait, so add an offset
    if abs(err) < 0.03:
        wz = 0.0
    else:
        wz = 2.5 * err + (0.25 if err > 0 else -0.25)
    wz = clamp(wz, -1.0, 1.0)
    return out(vx, wz, head)
