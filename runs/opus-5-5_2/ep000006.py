import math


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def _sgn(v):
    return 1.0 if v >= 0 else -1.0


KICK_F = 0.08
KICK_L = 0.0435
VFWD = 0.25
WTURN = 1.5


def _zone(bf, bl, side, m=0.0):
    if bf is None or bl is None or side == 0:
        return False
    if not (0.062 + m <= bf <= 0.098 - m):
        return False
    s = bl * side
    return 0.022 + m <= s <= 0.064 - m


def _moved(mem, n):
    h = mem["hist"]
    if len(h) <= n:
        return 0.0, 0.0
    a = h[-1 - n]
    b = h[-1]
    return math.hypot(b[1] - a[1], b[2] - a[2]), abs(b[3] - a[3])


def _stopped(mem):
    if len(mem["hist"]) < 4:
        return False
    d, y = _moved(mem, 2)
    return d < 0.004 and y < 0.03


def act(obs, mem):
    t = obs.get("time_s", 0.0) or 0.0
    out = {"vx": 0.0, "wz": 0.0, "head_down": 0.0, "kick": None}

    if "init" not in mem:
        mem["init"] = True
        mem["state"] = "search"
        mem["t_state"] = t
        mem["side"] = 0
        mem["tick"] = 0
        mem["yaw_acc"] = 0.0
        mem["hist"] = []
        mem["coast_f"] = 0.035
        mem["coast_b"] = 0.02
        mem["coast_t"] = 0.008
        mem["fm"] = "wait"
        mem["fm_t"] = t
        mem["fwd_since"] = None
        mem["s_dir"] = 1.0
    mem["tick"] += 1

    yaw = obs.get("yaw_rad") or 0.0
    if "last_yaw" in mem:
        mem["yaw_acc"] += _wrap(yaw - mem["last_yaw"])
    mem["last_yaw"] = yaw
    mem["hist"].append((t, obs.get("x_m") or 0.0, obs.get("y_m") or 0.0, mem["yaw_acc"]))
    if len(mem["hist"]) > 15:
        mem["hist"].pop(0)

    def go(s):
        mem["state"] = s
        mem["t_state"] = t

    def fm_go(m, **kw):
        mem["fm"] = m
        mem["fm_t"] = t
        for k, v in kw.items():
            mem[k] = v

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

    if st == "done":
        out["head_down"] = 0.3
        return out

    # ---------------- POST KICK ----------------
    if st == "postkick":
        out["head_down"] = 0.4
        if t_in < 1.5:
            return out
        if known and age < 1.5 and dist > 0.3:
            go("done")
            return out
        if spd is not None and spd > 0.05 and t_in < 4.0:
            return out
        mem["side"] = 0
        go("coarse" if (known and age < 4.0) else "search")
        return out

    # ---------------- SEARCH ----------------
    if st == "search":
        if vis and known:
            go("coarse")
            st = "coarse"
            mem.pop("s_yaw0", None)
        else:
            if "s_yaw0" not in mem:
                mem["s_yaw0"] = mem["yaw_acc"]
            turned = abs(mem["yaw_acc"] - mem["s_yaw0"])
            rev = int(turned / (2 * math.pi))
            out["head_down"] = (0.38, 0.52, 0.25)[rev % 3]
            out["wz"] = WTURN * mem["s_dir"]
            return out

    if not known:
        go("search")
        return out

    # ---------------- KICK PREP ----------------
    if st == "kick":
        side = mem["side"]
        k = t - mem["t_state"]
        if k < 1.0:
            out["head_down"] = 0.6
            if not _zone(bf, bl, side, -0.002):
                go("fine")
                fm_go("wait")
            return out
        out["head_down"] = 0.0
        if k < 1.8:
            return out
        if not _zone(bf, bl, side, -0.002):
            go("fine")
            fm_go("wait")
            return out
        if not _stopped(mem):
            return out
        if spd is not None and spd > 0.03:
            return out
        out["kick"] = "left" if side > 0 else "right"
        return out

    # lost ball
    if (age > 4.0 and dist > 0.3) or age > 10.0:
        mem["s_dir"] = _sgn(bl)
        mem.pop("s_yaw0", None)
        go("search")
        return out

    # rolling ball: wait
    if spd is not None and spd > 0.08 and dist < 0.45:
        out["head_down"] = 0.5
        return out

    # ---------------- COARSE ----------------
    if st == "coarse":
        if dist > 0.6:
            out["head_down"] = 0.3
        elif dist > 0.35:
            out["head_down"] = 0.45
        else:
            out["head_down"] = 0.6

        if dist < 0.5:
            if mem["side"] == 0 or abs(bl) > 0.06:
                mem["side"] = 1 if bl >= 0 else -1
        else:
            mem["side"] = 0
        side = mem["side"]

        if dist < 0.24 and bf > 0.04:
            go("fine")
            fm_go("wait")
            mem["fwd_since"] = None
            return out

        ax = max(bf - 0.10, 0.05)
        ay = bl - side * KICK_L
        eb = math.atan2(ay, ax) if bf > 0 else math.atan2(bl, bf)
        if abs(eb) > 0.45 or bf < 0.0:
            out["wz"] = WTURN * _sgn(eb)
            mem["fwd_since"] = None
            return out

        if mem["fwd_since"] is None:
            mem["fwd_since"] = t
        d1, _ = _moved(mem, 5)
        moving = d1 > 0.02
        vx = VFWD
        if t - mem["fwd_since"] > 2.0 and not moving:
            vx = 0.3
        wz = _clamp(3.0 * eb, -1.5, 1.5)
        if abs(eb) < 0.06:
            wz = 0.0
        elif not moving:
            wz = 0.0  # start straight from standstill
        elif abs(wz) < 0.6:
            wz = 0.6 * _sgn(wz)
        out["vx"], out["wz"] = vx, wz
        return out

    # ---------------- FINE ----------------
    out["head_down"] = 0.6
    side = mem["side"]
    if side == 0:
        side = 1 if bl >= 0 else -1
        mem["side"] = side
    el = bl - side * KICK_L
    fm = mem["fm"]
    ft = t - mem["fm_t"]

    if fm == "wait":
        if ft < 0.8 or (not _stopped(mem) and ft < 3.0):
            return out
        # learn coasting
        lr = mem.pop("learn", None)
        if lr == "f":
            c = mem["stop_val"] - bf
            mem["coast_f"] = _clamp(0.5 * mem["coast_f"] + 0.5 * c, 0.0, 0.08)
        elif lr == "b":
            c = bf - mem["stop_val"]
            mem["coast_b"] = _clamp(0.5 * mem["coast_b"] + 0.5 * c, 0.0, 0.06)
        elif lr == "t":
            c = mem["t_sgn"] * (mem["stop_val"] - el)
            mem["coast_t"] = _clamp(0.5 * mem["coast_t"] + 0.5 * c, 0.0, 0.04)
        # decide
        if bf > 0.30 or dist > 0.32 or bf < -0.02:
            mem["fwd_since"] = None
            go("coarse")
            return out
        if abs(bl) > 0.018 and _sgn(bl) != side and abs(bl - (-side) * KICK_L) < abs(el):
            side = -side
            mem["side"] = side
            el = bl - side * KICK_L
        if _zone(bf, bl, side, 0.003):
            go("kick")
            return out
        if abs(el) > 0.016:
            if bf < 0.10:
                fm_go("back", tgt=0.15, b_start=bf)
            else:
                fm_go("turn", t_sgn=_sgn(el))
            return out
        if bf > 0.095:
            fm_go("fwd", f_start=bf)
            return out
        if bf < 0.065:
            fm_go("back", tgt=0.08, b_start=bf)
            return out
        go("kick")
        return out

    if fm == "fwd":
        d1, _ = _moved(mem, 7)
        out["vx"] = 0.3 if (ft > 1.5 and d1 < 0.01) else VFWD
        thr = KICK_F + mem["coast_f"]
        start = mem["f_start"]
        stop = bf <= thr if start > thr + 0.005 else bf <= start - 0.004
        if stop or abs(el) > 0.03 or ft > 8.0:
            fm_go("wait", learn=("f" if stop else None), stop_val=bf)
            out["vx"] = 0.0
        return out

    if fm == "back":
        d1, _ = _moved(mem, 7)
        out["vx"] = -0.3 if (ft > 1.5 and d1 < 0.01) else -VFWD
        thr = mem["tgt"] - mem["coast_b"]
        start = mem["b_start"]
        stop = bf >= thr if start < thr - 0.005 else bf >= start + 0.004
        if stop or ft > 5.0 or bf > 0.25:
            fm_go("wait", learn=("b" if stop else None), stop_val=bf)
            out["vx"] = 0.0
        return out

    if fm == "turn":
        s = mem["t_sgn"]
        out["wz"] = WTURN * s
        stop = s * el <= mem["coast_t"]
        if stop or ft > 4.0 or bf < 0.06:
            fm_go("wait", learn=("t" if stop else None), stop_val=el)
            out["wz"] = 0.0
        return out

    fm_go("wait")
    return out
