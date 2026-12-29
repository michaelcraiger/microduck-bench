import math

TRUST = 0.22      # vision readings closer than this are corrupted by the beak
KF = 0.085        # desired final ball forward distance (trunk frame)
KL = 0.043        # desired lateral offset toward kicking side
VF = 0.25


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def _sgn(v):
    return 1.0 if v >= 0 else -1.0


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


def _zone(rf, rl, side, m=0.0):
    if side == 0:
        return False
    if not (0.064 + m <= rf <= 0.098 - m):
        return False
    s = rl * side
    return 0.024 + m <= s <= 0.062 - m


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
        mem["W"] = None
        mem["tW"] = -99.0
        mem["coast_f"] = 0.035
        mem["coast_y"] = 0.12
        mem["s_dir"] = 1.0
        mem["walk_tick"] = -5
        mem["fwd_since"] = t
        mem["pulses"] = 0
        mem["settle_fails"] = 0
        mem["learn_f"] = None
        mem["learn_y"] = None
    mem["tick"] += 1
    tick = mem["tick"]

    x = obs.get("x_m") or 0.0
    y = obs.get("y_m") or 0.0
    yaw = obs.get("yaw_rad") or 0.0
    if "last_yaw" in mem:
        mem["yaw_acc"] += _wrap(yaw - mem["last_yaw"])
    mem["last_yaw"] = yaw
    mem["hist"].append((t, x, y, mem["yaw_acc"]))
    if len(mem["hist"]) > 20:
        mem["hist"].pop(0)
    c = math.cos(yaw)
    s = math.sin(yaw)

    def go(st):
        mem["state"] = st
        mem["t_state"] = t

    if obs.get("kicking"):
        if mem["state"] != "postkick":
            go("postkick")
            mem["W"] = None
            mem["side"] = 0
        mem["t_state"] = t  # postkick timer counts from end of kick
        return out

    vis = bool(obs.get("ball_visible"))
    bf = obs.get("ball_forward_m")
    bl = obs.get("ball_left_m")
    age = obs.get("ball_age_s")
    spd = obs.get("ball_speed_mps")
    fresh_spd = spd if (spd is not None and age is not None and age < 0.5) else None

    # ---- world-frame ball estimate from trustworthy sightings only ----
    if vis and bf is not None and bl is not None and age is not None and age < 0.3:
        d = math.hypot(bf, bl)
        if d >= TRUST and (fresh_spd is None or fresh_spd < 0.15):
            wx = x + bf * c - bl * s
            wy = y + bf * s + bl * c
            W = mem["W"]
            if W is not None and math.hypot(wx - W[0], wy - W[1]) < 0.08:
                mem["W"] = (0.5 * W[0] + 0.5 * wx, 0.5 * W[1] + 0.5 * wy)
            else:
                mem["W"] = (wx, wy)
            mem["tW"] = t

    def rel():
        W = mem["W"]
        dx = W[0] - x
        dy = W[1] - y
        return dx * c + dy * s, -dx * s + dy * c

    def walk(vx, wz):
        if mem["walk_tick"] != tick - 1:
            mem["fwd_since"] = t
        mem["walk_tick"] = tick
        d3, _ = _moved(mem, 3)
        if d3 < 0.008:
            wz = 0.0  # start straight from standstill (gait stalls otherwise)
        d10, _ = _moved(mem, 10)
        if t - mem["fwd_since"] > 2.0 and d10 < 0.02:
            vx = 0.3 if vx > 0 else -0.3
            wz = 0.0
        return vx, _clamp(wz, -1.5, 1.5)

    st = mem["state"]
    t_in = t - mem["t_state"]
    W = mem["W"]
    w_fresh = W is not None and (t - mem["tW"]) < 0.5

    # ---------------- DONE ----------------
    if st == "done":
        out["head_down"] = 0.3
        return out

    # ---------------- POST KICK ----------------
    if st == "postkick":
        out["head_down"] = 0.5
        if t_in < 1.0:
            return out
        if fresh_spd is not None and fresh_spd > 0.05 and t_in < 5.0:
            return out
        if W is not None:
            rf, rl = rel()
            d = math.hypot(rf, rl)
            if d > 0.35:
                go("done")
                return out
            if t_in > 2.0:
                mem["side"] = 0
                mem["pulses"] = 0
                mem["al"] = "wait"
                mem["al_t"] = t
                go("align")
                return out
        if t_in > 2.5:
            go("backoff")
        return out

    # ---------------- SEARCH ----------------
    if st == "search":
        if w_fresh:
            go("approach")
            mem["side"] = 0
            out["head_down"] = 0.45
            return out
        if vis and bf is not None and bl is not None and math.hypot(bf, bl) < TRUST:
            go("backoff")
            return out
        if "s_yaw0" not in mem:
            mem["s_yaw0"] = mem["yaw_acc"]
        turned = abs(mem["yaw_acc"] - mem["s_yaw0"])
        rev = int(turned / (2 * math.pi))
        out["head_down"] = (0.38, 0.52, 0.25)[rev % 3]
        out["wz"] = 1.5 * mem["s_dir"]
        return out
    mem.pop("s_yaw0", None)

    def to_search():
        if W is not None:
            _, rl0 = rel()
            mem["s_dir"] = _sgn(rl0)
        go("search")

    # ---------------- BACKOFF ----------------
    if st == "backoff":
        out["head_down"] = 0.6
        done = t_in > 4.0
        if W is not None:
            rf, rl = rel()
            if rf >= 0.30:
                done = True
            if w_fresh and math.hypot(rf, rl) >= 0.27 and t_in > 0.6:
                done = True
        if done:
            go("pause")
            return out
        out["vx"], out["wz"] = walk(-VF, 0.0)
        return out

    # ---------------- PAUSE (after backoff) ----------------
    if st == "pause":
        out["head_down"] = 0.6
        if t_in < 0.8 or (not _stopped(mem) and t_in < 2.5):
            return out
        if W is not None and (t - mem["tW"]) < 1.5:
            mem["pulses"] = 0
            mem["al"] = "wait"
            mem["al_t"] = t
            go("align")
            return out
        if t_in > 3.0:
            to_search()
        return out

    if W is None:
        go("backoff" if (vis and bf is not None) else "search")
        return out

    rf, rl = rel()
    d = math.hypot(rf, rl)

    # ---------------- ALIGN (turn in place at ~0.3 m) ----------------
    if st == "align":
        out["head_down"] = 0.6
        al = mem.get("al", "wait")
        at = t - mem.get("al_t", t)
        if al == "turn":
            turned = abs(mem["yaw_acc"] - mem["y0"])
            if turned >= mem["y_tgt"] - mem["coast_y"] or at > 3.0:
                mem["learn_y"] = mem["yaw_acc"]
                mem["al"] = "wait"
                mem["al_t"] = t
                return out
            out["wz"] = 1.5 * mem["y_sgn"]
            return out
        # wait
        if at < 0.8 or (not _stopped(mem) and at < 2.5):
            return out
        if mem["learn_y"] is not None:
            co = abs(mem["yaw_acc"] - mem["learn_y"])
            mem["coast_y"] = _clamp(0.5 * mem["coast_y"] + 0.5 * co, 0.0, 0.4)
            mem["learn_y"] = None
        if t - mem["tW"] > 1.5:
            to_search()
            return out
        if d > 0.45 or rf < 0.15:
            go("approach")
            return out
        if mem["side"] == 0:
            mem["side"] = 1 if rl >= 0 else -1
        side = mem["side"]
        b = math.atan2(rl, rf)
        bstar = math.asin(_clamp(side * KL / max(d, 0.1), -0.9, 0.9))
        delta = _wrap(b - bstar)
        if abs(delta) < 0.07 or mem["pulses"] >= 4:
            go("approach")
            return out
        mem["pulses"] += 1
        mem["al"] = "turn"
        mem["al_t"] = t
        mem["y0"] = mem["yaw_acc"]
        mem["y_tgt"] = abs(delta)
        mem["y_sgn"] = _sgn(delta)
        out["wz"] = 1.5 * mem["y_sgn"]
        return out

    # ---------------- NUDGE (single short forward step) ----------------
    if st == "nudge":
        out["head_down"] = 0.0
        if tick - mem["nudge_tick0"] < mem["nudge_n"]:
            out["vx"] = 0.3
            return out
        go("settle")
        return out

    # ---------------- SETTLE / KICK ----------------
    if st == "settle":
        out["head_down"] = 0.0
        if t_in < 1.0 or (not _stopped(mem) and t_in < 3.0):
            return out
        lf = mem["learn_f"]
        if lf is not None:
            sx, sy, syaw = lf
            co = (x - sx) * math.cos(syaw) + (y - sy) * math.sin(syaw)
            mem["coast_f"] = _clamp(0.5 * mem["coast_f"] + 0.5 * co, 0.0, 0.1)
            mem["learn_f"] = None
        side = mem["side"]
        if side == 0:
            side = 1 if rl >= 0 else -1
            mem["side"] = side
        if not _zone(rf, rl, side) and _zone(rf, rl, -side):
            side = -side
            mem["side"] = side
        if _zone(rf, rl, side):
            if fresh_spd is not None and fresh_spd > 0.03:
                return out
            if t_in > 6.0:  # kick never started
                mem["settle_fails"] += 1
                go("backoff")
                return out
            out["kick"] = "left" if side > 0 else "right"
            return out
        e = rl - side * KL
        mem["settle_fails"] += 1
        if mem["settle_fails"] <= 3 and 0.098 < rf < 0.18 and abs(e) <= 0.025:
            if rf - KF > mem["coast_f"] + 0.012:
                go("approach")
            else:
                mem["nudge_tick0"] = tick
                mem["nudge_n"] = 1
                go("nudge")
            return out
        go("backoff")
        return out

    # ---------------- APPROACH ----------------
    if t - mem["tW"] > 8.0 and rf > 0.21:
        to_search()
        return out

    if fresh_spd is not None and fresh_spd > 0.1 and d < 0.45:
        out["head_down"] = 0.5
        return out

    if d < 0.5:
        if mem["side"] == 0:
            mem["side"] = 1 if rl >= 0 else -1
        elif d > 0.25 and abs(rl) > 0.07 and _sgn(rl) != mem["side"]:
            mem["side"] = -mem["side"]
    else:
        mem["side"] = 0
    side = mem["side"]
    e = rl - side * KL

    # arrival: stop early by learned coast distance
    if 0.04 < rf <= KF + mem["coast_f"] and abs(e) <= 0.035:
        mem["learn_f"] = (x, y, yaw)
        go("settle")
        return out

    blind = rf < 0.21
    if blind:
        out["head_down"] = 0.0
        if abs(e) > 0.035 or rf <= 0.04:
            go("backoff")
            return out
        eb = math.atan2(e, max(rf - KF, 0.06))
        wz = 0.5 * _sgn(eb) if abs(eb) > 0.15 else 0.0
        out["vx"], out["wz"] = walk(VF, wz)
        return out

    if d > 0.6:
        out["head_down"] = 0.3
    elif d > 0.4:
        out["head_down"] = 0.45
    else:
        out["head_down"] = 0.6

    if rf > 0:
        eb = math.atan2(e, max(rf - KF, 0.06))
    else:
        eb = math.atan2(rl, rf)
    if abs(eb) > 0.5 or rf < 0:
        out["wz"] = 1.5 * _sgn(eb)
        return out

    wz = _clamp(2.5 * eb, -1.2, 1.2)
    if abs(eb) < 0.07:
        wz = 0.0
    elif abs(wz) < 0.5:
        wz = 0.5 * _sgn(wz)
    out["vx"], out["wz"] = walk(VF, wz)
    return out
