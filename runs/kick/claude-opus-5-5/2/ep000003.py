import math


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


KICK_F = 0.08
KICK_L = 0.042

# turn styles: (vx, |wz|)
TURN_MODES = [(0.0, 1.5), (0.08, 1.5), (0.15, 1.5), (0.22, 1.3), (-0.12, 1.5), (0.28, 1.0)]


def _in_zone(bf, bl, side, tight=0.0):
    if bf is None or bl is None or side == 0:
        return False
    if not (0.062 + tight <= bf <= 0.098 - tight):
        return False
    s = bl * side
    return 0.022 + tight <= s <= 0.063 - tight


def _turn(mem, t, sign, mag=1.5):
    """Turn with self-evaluation; escalate style if yaw doesn't change."""
    b = mem.get("tb")
    if b is None or b["sign"] != sign or mem["tick"] - b["last"] > 1:
        b = {"sign": sign, "t0": t, "y0": mem["yaw_acc"], "last": mem["tick"],
             "mode": mem["turn_mode"]}
        mem["tb"] = b
    b["last"] = mem["tick"]
    el = t - b["t0"]
    if el >= 2.4:
        rate = abs(mem["yaw_acc"] - b["y0"]) / el
        if rate < 0.25:
            mem["turn_mode"] = (mem["turn_mode"] + 1) % len(TURN_MODES)
            mem["turn_ok"] = False
        else:
            mem["turn_ok"] = True
        b["t0"] = t
        b["y0"] = mem["yaw_acc"]
    vx, wmax = TURN_MODES[mem["turn_mode"]]
    w = _clamp(mag, 0.9, wmax)
    return vx, sign * w


def _fwd(mem, t, v, wz=0.0):
    """Forward walking with stall detection raising the minimum speed."""
    v = max(v, mem["vmin"])
    v = _clamp(v, 0.0, 0.3)
    b = mem.get("fb")
    if b is None or mem["tick"] - b["last"] > 1:
        b = {"t0": t, "x0": mem["x"], "y0": mem["y"], "last": mem["tick"]}
        mem["fb"] = b
    b["last"] = mem["tick"]
    el = t - b["t0"]
    if el >= 2.0:
        d = math.hypot(mem["x"] - b["x0"], mem["y"] - b["y0"])
        if d < 0.03 and mem["vmin"] < 0.25:
            mem["vmin"] = min(0.25, mem["vmin"] + 0.04)
        b["t0"] = t
        b["x0"] = mem["x"]
        b["y0"] = mem["y"]
    return v, _clamp(wz, -1.5, 1.5)


def act(obs, mem):
    t = obs.get("time_s", 0.0) or 0.0
    out = {"vx": 0.0, "wz": 0.0, "head_down": 0.0, "kick": None}

    mem.setdefault("state", "search")
    mem.setdefault("side", 0)
    mem.setdefault("tick", 0)
    mem.setdefault("turn_mode", 0)
    mem.setdefault("turn_ok", False)
    mem.setdefault("vmin", 0.1)
    mem.setdefault("yaw_acc", 0.0)
    mem["tick"] += 1

    yaw = obs.get("yaw_rad") or 0.0
    if "last_yaw" in mem:
        mem["yaw_acc"] += _wrap(yaw - mem["last_yaw"])
    mem["last_yaw"] = yaw
    mem["x"] = obs.get("x_m") or 0.0
    mem["y"] = obs.get("y_m") or 0.0

    if "t_state" not in mem:
        mem["t_state"] = t

    def go(s):
        mem["state"] = s
        mem["t_state"] = t

    if obs.get("kicking"):
        if mem["state"] != "postkick":
            go("postkick")
        return out

    st = mem["state"]
    t_in = t - mem["t_state"]

    bf = obs.get("ball_forward_m")
    bl = obs.get("ball_left_m")
    age = obs.get("ball_age_s")
    vis = bool(obs.get("ball_visible"))
    spd = obs.get("ball_speed_mps")
    known = bf is not None and bl is not None and age is not None
    dist = math.hypot(bf, bl) if known else None
    bearing = math.atan2(bl, bf) if known else 0.0

    if st == "done":
        out["head_down"] = 0.3
        return out

    # ---------------- POST KICK ----------------
    if st == "postkick":
        out["head_down"] = 0.35
        if t_in < 1.5:
            return out
        if known and age < 1.5 and dist > 0.35:
            go("done")
            return out
        if spd is not None and spd > 0.05 and t_in < 4.0:
            return out
        mem["side"] = 0
        go("approach" if (known and age < 4.0) else "search")
        return out

    # ---------------- SEARCH ----------------
    if st == "search":
        if vis and known:
            go("approach")
            st = "approach"
        else:
            if "s_yaw0" not in mem:
                mem["s_yaw0"] = mem["yaw_acc"]
                mem["s_dir"] = -1.0 if (known and bl < 0) else 1.0
            turned = abs(mem["yaw_acc"] - mem["s_yaw0"])
            rev = int(turned / (2 * math.pi))
            out["head_down"] = (0.38, 0.52, 0.25)[rev % 3]
            vx, wz = _turn(mem, t, mem["s_dir"], 1.5)
            out["vx"] = vx
            out["wz"] = wz
            return out
    mem.pop("s_yaw0", None)

    # ---------------- SETTLE / KICK ----------------
    if st == "settle":
        out["head_down"] = 0.0
        if not known:
            go("search")
            return out
        side = mem["side"]
        if not _in_zone(bf, bl, side):
            go("approach")
            return out
        if t_in < 1.2:
            return out
        if spd is not None and spd > 0.03:
            return out
        out["kick"] = "left" if side > 0 else "right"
        return out

    # ---------------- APPROACH ----------------
    if not known:
        go("search")
        return out
    if (age > 4.0 and dist > 0.3) or age > 10.0:
        go("search")
        mem["s_dir"] = 1.0 if bl >= 0 else -1.0
        return out

    if dist > 0.6:
        out["head_down"] = 0.3
    elif dist > 0.35:
        out["head_down"] = 0.45
    else:
        out["head_down"] = 0.6

    if spd is not None and spd > 0.08 and dist < 0.4:
        return out

    # kicking foot
    if dist < 0.3:
        if mem["side"] == 0 or abs(bl) > 0.03:
            mem["side"] = 1 if bl >= 0 else -1
    elif dist > 0.45:
        mem["side"] = 0
    side = mem["side"]

    if _in_zone(bf, bl, side, 0.004):
        go("settle")
        out["head_down"] = 0.0
        return out

    # coarse approach
    if dist >= 0.22:
        tl = side * KICK_L
        eb = _wrap(math.atan2(bl - tl, bf))
        if abs(eb) > 0.5 or bf < 0:
            sgn = 1.0 if eb > 0 else -1.0
            vx, wz = _turn(mem, t, sgn, 2.0 * abs(eb))
            if dist < 0.35 and vx > 0.1:
                vx = 0.1
            out["vx"], out["wz"] = vx, wz
        else:
            v = _clamp(0.5 * (dist - 0.15), 0.1, 0.25)
            wz = _clamp(1.8 * eb, -1.2, 1.2)
            if abs(wz) < 0.3:
                wz = 0.0
            out["vx"], out["wz"] = _fwd(mem, t, v, wz)
        return out

    # fine alignment
    if side == 0:
        side = 1 if bl >= 0 else -1
        mem["side"] = side
    tl = side * KICK_L
    el = bl - tl
    ef = bf - KICK_F

    if bf < 0.05 or (bf < 0.1 and abs(el) > 0.025):
        out["vx"] = -max(0.1, mem["vmin"])
        return out

    if abs(el) > 0.014:
        # rotating by theta shifts ball sideways by about bf*theta
        th = el / max(bf, 0.08)
        if mem["tick"] % 2 == 0:
            return out
        sgn = 1.0 if th > 0 else -1.0
        vx, wz = _turn(mem, t, sgn, _clamp(3.0 * abs(th), 0.9, 1.5))
        if vx > 0 and bf < 0.14:
            vx = -0.08
        out["vx"], out["wz"] = _clamp(vx, -0.12, 0.12), wz
        return out

    if ef > 0.04:
        out["vx"], out["wz"] = _fwd(mem, t, 0.1)
        return out
    if ef > 0.012:
        if mem["tick"] % 2 == 0:
            return out
        out["vx"], out["wz"] = _fwd(mem, t, 0.1)
        return out
    if ef < -0.012:
        out["vx"] = -max(0.1, mem["vmin"])
        return out

    if _in_zone(bf, bl, side):
        go("settle")
        out["head_down"] = 0.0
    return out
