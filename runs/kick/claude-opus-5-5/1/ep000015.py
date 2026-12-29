import math

# Diagnosis of version 4, from its traces:
# 1. Attempt 2 (no kick in 120 s) and attempt 3 (100 s of looping) both failed
#    for the same reason: fine lateral alignment at ~0.22-0.28 m with in-place
#    turn pulses. One 1.5 rad/s pulse turns 0.1-0.4 rad, so the lateral position
#    of a ball 0.25 m away jumps by 0.03-0.1 m. The target window is +/-0.015 m,
#    so TURN <-> MEASURE <-> BACKUP oscillated forever. Every stop-and-restart
#    also risked the gait not starting.
#    Steering while walking forward (vx ~0.2, wz +/-0.5) gives fine, reliable yaw
#    changes. The fastest successes (V3 attempt 2, V4 attempt 1) aligned this way.
#    Fix: no stop before the final walk-in. Pursue the kick point (ball offset by
#    the foot) continuously from far away, keep steering during the blind
#    walk-in, then stop once.
# 2. A centred ball (l ~ 0) left the foot choice ambiguous, and the offset was
#    only applied near the ball. Fix: apply the full foot offset at every
#    distance, with hysteresis on the foot choice. At the kick, use whichever
#    foot the ball is on.
# 3. Lateral fixes after the robot has stopped are done close to the ball (~0.1 m),
#    where a coarse turn pulse moves the ball only ~0.015 m. The pulse gain is
#    learned from odometry, and at most 3 pulses are made per approach.
# 4. Near, occluded readings overestimate distance, but their bearing is
#    reliable. Rescale their lateral value to the dead-reckoned distance.
# Every state is bounded. Tolerances loosen with time and retries.

CAM_H = 0.165
FT = 0.085
LAT_T = 0.043
GOOD_F = 0.21


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _sgn(v):
    return 1.0 if v >= 0 else -1.0


def _wrap(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


def _out(vx=0.0, wz=0.0, head=0.3, kick=None):
    return {"vx": _clamp(vx, -0.3, 0.3), "wz": _clamp(wz, -1.5, 1.5),
            "head_down": _clamp(head, 0.0, 0.6), "kick": kick}


def _head_for(d):
    if d < 0.42:
        return 0.6
    return _clamp(math.atan2(CAM_H, max(d, 0.05)) - 0.03, 0.08, 0.6)


def _to_world(f, l, x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return (x + f * c - l * s, y + f * s + l * c)


def _to_rel(p, x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = p[0] - x, p[1] - y
    return (dx * c + dy * s, -dx * s + dy * c)


def _sight(obs, mem, x, y, yaw, t):
    if not obs.get("ball_visible"):
        return
    fo = obs.get("ball_forward_m")
    lo = obs.get("ball_left_m")
    if fo is None or lo is None or fo <= 0.02:
        return
    head = obs.get("head_down")
    if head is None:
        head = mem["last_head"]
    dep = math.atan2(CAM_H, fo) - head
    if dep < -0.33:
        return
    clean = fo >= GOOD_F and dep <= 0.12
    w = _to_world(fo, lo, x, y, yaw)
    est = mem["est"]
    if est is None:
        if clean:
            mem["est"] = w
            mem["est_clean"] = True
            mem["last_good"] = t
        elif fo < GOOD_F:
            f2 = max(fo - 0.06, 0.06)
            mem["est"] = _to_world(f2, lo * f2 / fo, x, y, yaw)
            mem["est_clean"] = False
        else:
            mem["est"] = w
            mem["est_clean"] = False
        mem["last_seen"] = t
        return
    fe, le = _to_rel(est, x, y, yaw)
    de = math.hypot(fe, le)
    if head < 0.3 and de < 0.45:
        return
    rd = math.hypot(fo, lo)
    jump = math.hypot(w[0] - est[0], w[1] - est[1])
    if rd > de + 0.15 and jump > 0.2 and mem["est_clean"] and t - mem["last_good"] < 3.0:
        r = mem["rej"]
        r.append(w)
        if len(r) > 5:
            r.pop(0)
        if clean and len(r) >= 5 and all(
                math.hypot(p[0] - w[0], p[1] - w[1]) < 0.08 for p in r):
            mem["est"] = w
            mem["last_good"] = t
            mem["last_seen"] = t
            mem["rej"] = []
        return
    mem["rej"] = []
    if clean:
        if jump < 0.06 and mem["est_clean"]:
            mem["est"] = ((est[0] + w[0]) * 0.5, (est[1] + w[1]) * 0.5)
        else:
            mem["est"] = w
        mem["est_clean"] = True
        mem["last_good"] = t
    else:
        fe2 = min(fe, fo)
        if fe2 > 0.04:
            lcor = fe2 * lo / fo
            le2 = 0.6 * le + 0.4 * lcor
        else:
            le2 = le
        mem["est"] = _to_world(fe2, le2, x, y, yaw)
    mem["last_seen"] = t


def _enter(mem, st, t, x, y, yaw):
    mem["state"] = st
    mem["n"] = 0
    mem["cnt"] = 0
    if st == "FINAL":
        mem["stop_f"] = FT + mem["coast"]
        mem["nudge"] = False
    if st == "BACKUP":
        mem["nudges"] = 0
        mem["turns"] = 0


def _stall(mem, res, x, y):
    if mem["wig"] > 0:
        mem["wig"] -= 1
        res["wz"] = 1.5 * mem["wig_s"]
        mem["wig_s"] = -mem["wig_s"]
        return res
    if abs(res["vx"]) < 0.15 or abs(res["wz"]) >= 1.0:
        mem["mh"] = []
        return res
    h = mem["mh"]
    h.append((x, y))
    if len(h) > 4:
        h.pop(0)
    if len(h) == 4 and math.hypot(h[-1][0] - h[0][0], h[-1][1] - h[0][1]) < 0.012:
        mem["mh"] = []
        res["wz"] = 1.5 * mem["wig_s"]
        mem["wig_s"] = -mem["wig_s"]
    return res


def act(obs, mem):
    t = obs.get("time_s") or 0.0
    x = obs.get("x_m") or 0.0
    y = obs.get("y_m") or 0.0
    yaw = obs.get("yaw_rad") or 0.0
    if "state" not in mem:
        mem.update(state="SEARCH", t0=t, tick=0, est=None, est_clean=False,
                   last_seen=-99.0, last_good=-99.0, rej=[], side=None,
                   search_dir=1.0, coast=0.03, trate=0.15, tlearn=False,
                   turn_k=1, turn_dir=1.0, turn_yaw0=0.0, n=0, cnt=0,
                   turns=0, nudges=0, nudge=False, retries=0, kicks=0, krej=0,
                   kick_t=-99.0, kick_seen=False, stop_f=FT + 0.03,
                   stop_pos=None, stop_yaw=0.0, post_t=0.0, last_head=0.3,
                   mh=[], wig=0, wig_s=1.0)
    mem["tick"] += 1
    elapsed = t - mem["t0"]
    spd = obs.get("ball_speed_mps") or 0.0

    if obs.get("kicking"):
        mem["kick_seen"] = True
        mem["state"] = "KICKING"
        mem["mh"] = []
        mem["wig"] = 0
        mem["last_head"] = 0.0
        return _out(0, 0, 0.0)
    if mem["state"] == "KICKING":
        if not mem["kick_seen"] and t - mem["kick_t"] < 0.6:
            return _out(0, 0, 0.0)
        if not mem["kick_seen"]:
            mem["krej"] += 1
            if mem["krej"] >= 2:
                mem["krej"] = 0
                _enter(mem, "BACKUP", t, x, y, yaw)
            else:
                _enter(mem, "SETTLE", t, x, y, yaw)
                mem["stop_pos"] = None
        else:
            mem["state"] = "POST"
            mem["post_t"] = t
            mem["est"] = None
            mem["est_clean"] = False
            mem["last_good"] = -99.0
            mem["rej"] = []
            mem["turns"] = 0
            mem["nudges"] = 0
            mem["side"] = None

    _sight(obs, mem, x, y, yaw, t)
    res = _decide(mem, t, x, y, yaw, elapsed, spd)
    if res["kick"] is None:
        res = _stall(mem, res, x, y)
    else:
        mem["mh"] = []
        mem["wig"] = 0
    mem["last_head"] = res["head_down"]
    return res


def _start_turn(mem, f, l, side, t, x, y, yaw):
    d = max(math.hypot(f, l), 0.06)
    theta = math.atan2(l, f) - math.asin(_clamp(side * LAT_T / d, -0.9, 0.9))
    rate = mem["trate"]
    if abs(theta) < 0.4 * rate:
        return None
    k = max(1, min(4, int(round(abs(theta) / rate))))
    _enter(mem, "TURN", t, x, y, yaw)
    mem["turns"] += 1
    mem["turn_k"] = k
    mem["turn_dir"] = _sgn(theta)
    mem["turn_yaw0"] = yaw
    mem["tlearn"] = True
    mem["cnt"] = 1
    return _out(0, 1.5 * mem["turn_dir"], 0.0)


def _steer(err, f, close=False):
    b = math.atan2(err, max(f, 0.08))
    dead = 0.08 if close else 0.05
    if abs(b) < dead:
        return 0.0
    return 0.5 * _sgn(b)


def _decide(mem, t, x, y, yaw, elapsed, spd):
    st = mem["state"]
    est = mem["est"]
    f = l = dist = None
    if est is not None:
        f, l = _to_rel(est, x, y, yaw)
        dist = math.hypot(f, l)

    loose = elapsed > 35.0 or mem["retries"] >= 3
    late = elapsed > 48.0
    l_tol = 0.014 + (0.004 if loose else 0.0) + (0.004 if late else 0.0)
    f_lo = 0.064 - (0.006 if loose else 0.0) - (0.006 if late else 0.0)
    f_hi = 0.104 + (0.006 if loose else 0.0) + (0.006 if late else 0.0)

    if est is None and st not in ("SEARCH", "POST"):
        mem["state"] = st = "SEARCH"

    # ---------------- after a kick (episode continues => it failed) ----------------
    if st == "POST":
        el = t - mem["post_t"]
        if el < 1.0:
            return _out(0, 0, 0.5)
        seen = est is not None and mem["last_seen"] >= mem["post_t"]
        if seen and t - mem["last_seen"] < 1.0:
            if spd > 0.08 and el < 5.0:
                return _out(0, 0, _head_for(dist))
            mem["side"] = None
            if f < 0.19 and abs(l) < 0.15:
                _enter(mem, "BACKUP", t, x, y, yaw)
                return _out(-0.3, 0, 0.6)
            mem["state"] = st = "APPROACH"
        elif el < 3.6:
            return _out(-0.3, 0, 0.55)
        else:
            mem["est"] = None
            est = None
            mem["state"] = st = "SEARCH"

    # ---------------- search ----------------
    if st == "SEARCH":
        if est is not None and mem["last_seen"] == t:
            mem["side"] = None
            mem["state"] = st = "APPROACH"
        else:
            heads = (0.22, 0.45) if mem["kicks"] == 0 else (0.3, 0.6)
            head = heads[(mem["tick"] // 8) % len(heads)]
            return _out(0, 1.5 * mem["search_dir"], head)

    # ---------------- approach: pursue the kick point ----------------
    if st == "APPROACH":
        if t - mem["last_seen"] > 4.0:
            mem["search_dir"] = _sgn(l)
            mem["est"] = None
            mem["state"] = "SEARCH"
            return _out(0, 1.5 * mem["search_dir"], 0.4)
        if mem["side"] is None or (dist > 0.42 and abs(l) > 0.03):
            mem["side"] = _sgn(l)
        side = mem["side"]
        err = l - side * LAT_T
        if 0.0 < f < 0.19 and abs(l) < 0.15:
            if abs(err) <= l_tol + 0.01:
                _enter(mem, "FINAL", t, x, y, yaw)
                return _out(0.2, _steer(err, f, True), 0.6)
            mem["retries"] += 1
            _enter(mem, "BACKUP", t, x, y, yaw)
            return _out(-0.3, 0, 0.6)
        fresh = mem["est_clean"] and t - mem["last_good"] < 0.6
        if fresh and f <= 0.27 and abs(err) <= l_tol + 0.004:
            _enter(mem, "FINAL", t, x, y, yaw)
            return _out(0.2, _steer(err, f), 0.6)
        b = math.atan2(err, max(f, 0.05))
        head = _head_for(dist)
        if abs(b) > 0.55 or f < 0.05:
            return _out(0, 1.5 * _sgn(b), head)
        if dist > 0.4:
            wz = _clamp(2.5 * b, -1.2, 1.2)
            if abs(b) < 0.03:
                wz = 0.0
            elif abs(wz) < 0.45:
                wz = 0.45 * _sgn(b)
        else:
            wz = 0.0 if abs(b) < 0.03 else _clamp(2.0 * b, -0.7, 0.7)
            if wz != 0.0 and abs(wz) < 0.45:
                wz = 0.45 * _sgn(b)
        vx = 0.25 if dist > 0.55 else (0.2 if dist > 0.38 else 0.18)
        return _out(vx, wz, head)

    # ---------------- blind walk-in with steering ----------------
    if st == "FINAL":
        mem["cnt"] += 1
        if mem["side"] is None:
            mem["side"] = _sgn(l)
        err = l - mem["side"] * LAT_T
        if f > 0.36:
            mem["state"] = "APPROACH"
            return _out(0.2, 0, _head_for(dist))
        if abs(err) > l_tol + 0.025:
            if f >= 0.2:
                mem["state"] = "APPROACH"
                return _out(0.18, _steer(err, f), 0.6)
            mem["retries"] += 1
            _enter(mem, "BACKUP", t, x, y, yaw)
            return _out(-0.3, 0, 0.6)
        if f <= mem["stop_f"]:
            mem["stop_pos"] = None if mem["nudge"] else (x, y)
            mem["stop_yaw"] = yaw
            _enter(mem, "SETTLE", t, x, y, yaw)
            return _out(0, 0, 0.0)
        if mem["cnt"] > 30:
            mem["retries"] += 1
            _enter(mem, "BACKUP", t, x, y, yaw)
            return _out(-0.3, 0, 0.6)
        return _out(0.2, _steer(err, f, f < 0.14), 0.6)

    # ---------------- in-place turn pulse (only when close) ----------------
    if st == "TURN":
        mem["cnt"] += 1
        if mem["cnt"] <= mem["turn_k"]:
            return _out(0, 1.5 * mem["turn_dir"], 0.0)
        mem["stop_pos"] = None
        _enter(mem, "SETTLE", t, x, y, yaw)
        return _out(0, 0, 0.0)

    # ---------------- back up for room / view ----------------
    if st == "BACKUP":
        mem["cnt"] += 1
        fresh = mem["est_clean"] and t - mem["last_good"] < 0.4
        if (fresh and f >= 0.33 and mem["cnt"] >= 3) or mem["cnt"] > 16:
            mem["state"] = "APPROACH"
            mem["side"] = None
            mem["last_seen"] = max(mem["last_seen"], t - 2.0)
            return _out(0.18, 0, _head_for(dist))
        return _out(-0.3, 0, 0.6)

    # ---------------- settle with level head, then kick ----------------
    if st == "SETTLE":
        mem["n"] += 1
        n = mem["n"]
        if n < 6:
            return _out(0, 0, 0.0)
        if n == 6:
            if mem["stop_pos"] is not None:
                h = mem["stop_yaw"]
                sp = mem["stop_pos"]
                c = (x - sp[0]) * math.cos(h) + (y - sp[1]) * math.sin(h)
                mem["coast"] = _clamp(0.5 * mem["coast"] + 0.5 * c, 0.0, 0.08)
                mem["stop_pos"] = None
            if mem["tlearn"]:
                dy = abs(_wrap(yaw - mem["turn_yaw0"]))
                mem["trate"] = _clamp(0.5 * mem["trate"] + 0.5 * dy / mem["turn_k"],
                                      0.04, 0.35)
                mem["tlearn"] = False
        if n < 8:
            return _out(0, 0, 0.0)
        if spd > 0.05 and t - mem["last_seen"] < 1.0 and n < 14:
            return _out(0, 0, 0.0)
        side = mem["side"] if mem["side"] is not None else _sgn(l)
        if abs(l) > 0.012:
            side = _sgn(l)
        mem["side"] = side
        err = l - side * LAT_T
        f_ok = f_lo <= f <= f_hi
        lat_ok = abs(err) <= l_tol + 0.003
        if f_ok and lat_ok:
            mem["kicks"] += 1
            mem["state"] = "KICKING"
            mem["kick_t"] = t
            mem["kick_seen"] = False
            return _out(0, 0, 0.0, "left" if side > 0 else "right")
        mem["retries"] += 1
        if (not lat_ok and abs(err) < 0.055 and f_lo - 0.01 <= f <= f_hi + 0.05
                and mem["turns"] < 3):
            r = _start_turn(mem, f, l, side, t, x, y, yaw)
            if r is not None:
                return r
        if (abs(err) <= l_tol + 0.008 and f_hi < f < 0.2 and mem["nudges"] < 2):
            mem["nudges"] += 1
            _enter(mem, "FINAL", t, x, y, yaw)
            mem["nudge"] = True
            mem["stop_f"] = min(FT + 0.5 * mem["coast"], f - 0.015)
            return _out(0.2, 0, 0.6)
        _enter(mem, "BACKUP", t, x, y, yaw)
        return _out(-0.3, 0, 0.6)

    mem["state"] = "SEARCH"
    return _out(0, 1.5 * mem["search_dir"], 0.3)
