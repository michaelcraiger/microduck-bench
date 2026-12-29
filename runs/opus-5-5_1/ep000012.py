import math

# Diagnosis of version 3, from its traces:
# 1. Forward walking from a standstill often never starts. In attempt 3, WALKIN sent
#    vx 0.23-0.28 with wz 0 for more than 4 s at a time, and the ball stayed at
#    0.29 m with yaw unchanged. Backing up at -0.3 after the failed kick also did
#    nothing. The robot loops BACKUP -> MEASURE -> BACKUP for 40 s.
#    Turning in place at wz 1.5 always starts at once, and walks that already had
#    some wz moving did start.
#    Fix: stall detection on odometry. If walking is commanded and the robot has
#    not moved for 0.6 s, inject a 2-tick +/- wz wiggle to start the gait.
#    Also avoid unnecessary stops: if lateral alignment is already good at about
#    0.28 m, go straight into the blind walk-in without stopping.
# 2. A bogus first sighting (1.06/0.70 for a ball really at 0.3 m) was locked in.
#    True near readings were then rejected as "jumps". Occlusion only ever makes
#    the ball look FARTHER, so nearer clean readings are now accepted at once.
#    Only far jumps need to persist before they are accepted.
# 3. Lateral alignment uses in-place turns to an exact target yaw. The turn lead
#    and the single-pulse gain are learned from odometry.
#    A nudge has its own stop point, so SETTLE <-> FINAL cannot loop.
#    Kicks that the robot rejects are detected.
#    Every state is bounded and tolerances loosen late in the attempt.
#    The episode only continues after a kick if that kick failed, so always retry.

CAM_H = 0.165
FT = 0.085
LAT_T = 0.042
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
            mem["est"] = _to_world(max(fo - 0.06, 0.06), lo, x, y, yaw)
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
        le2 = 0.75 * le + 0.25 * lo
        mem["est"] = _to_world(fe2, le2, x, y, yaw)
    mem["last_seen"] = t


def _enter(mem, st, t, x, y, yaw):
    mem["state"] = st
    mem["n"] = 0
    mem["cnt"] = 0
    if st == "MEASURE":
        mem["m_t0"] = t
    if st == "FINAL":
        mem["walk_yaw"] = yaw
        mem["stop_f"] = FT + mem["coast"]
        mem["nudge"] = False
    if st == "TURN":
        mem["turn_yaw0"] = yaw
    if st == "BACKUP":
        mem["nudges"] = 0


def _start_turn(mem, f, l, t, x, y, yaw):
    d = max(math.hypot(f, l), 0.1)
    s = mem["side"] if mem["side"] is not None else _sgn(l)
    theta = math.atan2(l, f) - math.asin(_clamp(s * LAT_T / d, -0.9, 0.9))
    if abs(theta) < 0.5 * mem["pgain"]:
        return None
    mem["turns"] += 1
    _enter(mem, "TURN", t, x, y, yaw)
    mem["cnt"] = 1
    mem["turn_target"] = yaw + theta
    mem["turn_dir"] = _sgn(theta)
    mem["pulse"] = abs(theta) <= mem["tlead"]
    mem["tlearn"] = (theta, mem["pulse"])
    return _out(0, 1.5 * mem["turn_dir"], 0.6)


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
        mem["wig"] = 1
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
                   search_dir=1.0, coast=0.03, tlead=0.08, pgain=0.1,
                   tlearn=None, turn_target=0.0, turn_dir=1.0, turn_yaw0=0.0,
                   pulse=False, n=0, cnt=0, m_t0=t, mfail=0, turns=0, nudges=0,
                   nudge=False, retries=0, kicks=0, krej=0, kick_t=-99.0,
                   kick_seen=False, walk_yaw=yaw, stop_f=FT + 0.03,
                   stop_pos=None, post_t=0.0, last_head=0.3, mh=[], wig=0,
                   wig_s=1.0)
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

    _sight(obs, mem, x, y, yaw, t)
    res = _decide(mem, t, x, y, yaw, elapsed, spd)
    if res["kick"] is None:
        res = _stall(mem, res, x, y)
    else:
        mem["mh"] = []
        mem["wig"] = 0
    mem["last_head"] = res["head_down"]
    return res


def _decide(mem, t, x, y, yaw, elapsed, spd):
    st = mem["state"]
    est = mem["est"]
    f = l = dist = None
    if est is not None:
        f, l = _to_rel(est, x, y, yaw)
        dist = math.hypot(f, l)

    loose = elapsed > 40.0 or mem["retries"] >= 4
    late = elapsed > 50.0
    l_tol = 0.015 + (0.006 if loose else 0.0) + (0.006 if late else 0.0)

    if est is None and st not in ("SEARCH", "POST"):
        mem["state"] = st = "SEARCH"

    # ---------------- after a kick (episode continues => kick failed) ----------------
    if st == "POST":
        el = t - mem["post_t"]
        if el < 1.0:
            return _out(0, 0, 0.5)
        seen = est is not None and mem["last_seen"] >= mem["post_t"]
        if seen and t - mem["last_seen"] < 1.0:
            if spd > 0.08 and el < 5.0:
                return _out(0, 0, _head_for(dist))
            mem["side"] = None
            if f < 0.2 and abs(l) < 0.15:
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
            heads = (0.22, 0.45) if mem["kicks"] == 0 else (0.25, 0.45, 0.6)
            head = heads[(mem["tick"] // 8) % len(heads)]
            return _out(0, 1.5 * mem["search_dir"], head)

    # ---------------- approach ----------------
    if st == "APPROACH":
        if t - mem["last_seen"] > 4.0:
            mem["search_dir"] = _sgn(l)
            mem["est"] = None
            mem["state"] = "SEARCH"
            return _out(0, 1.5 * mem["search_dir"], 0.4)
        if mem["side"] is None or dist > 0.45:
            mem["side"] = _sgn(l)
        lat_t = mem["side"] * LAT_T
        err = l - lat_t
        if 0.0 < f < 0.19 and abs(l) < 0.15:
            _enter(mem, "BACKUP", t, x, y, yaw)
            return _out(-0.3, 0, 0.6)
        fresh = mem["est_clean"] and t - mem["last_good"] < 0.6
        if fresh and f <= 0.28 and abs(l) < 0.2:
            if abs(err) > l_tol:
                r = _start_turn(mem, f, l, t, x, y, yaw)
                if r is not None:
                    return r
            _enter(mem, "FINAL", t, x, y, yaw)
            return _out(0.2, 0, 0.6)
        scale = min(1.0, 0.35 / max(dist, 0.05))
        b = math.atan2(l - lat_t * scale, max(f, 0.05))
        head = _head_for(dist)
        if abs(b) > 0.55 or f < 0.05:
            return _out(0, 1.5 * _sgn(b), head)
        wz = _clamp(2.5 * b, -1.2, 1.2)
        if abs(b) < 0.04:
            wz = 0.0
        elif abs(wz) < 0.45:
            wz = 0.45 * _sgn(b)
        vx = 0.25 if dist > 0.5 else (0.2 if dist > 0.38 else 0.18)
        return _out(vx, wz, head)

    # ---------------- in-place turn to a target yaw ----------------
    if st == "TURN":
        mem["cnt"] += 1
        rem = _wrap(mem["turn_target"] - yaw)
        if mem["pulse"]:
            if mem["cnt"] <= 1:
                return _out(0, 1.5 * mem["turn_dir"], 0.6)
        elif (abs(rem) > mem["tlead"] and rem * mem["turn_dir"] > 0
              and mem["cnt"] <= 15):
            return _out(0, 1.5 * mem["turn_dir"], 0.6)
        _enter(mem, "MEASURE", t, x, y, yaw)
        return _out(0, 0, 0.6)

    # ---------------- stand still, look down, measure ----------------
    if st == "MEASURE":
        mem["n"] += 1
        n = mem["n"]
        if n == 5 and mem["tlearn"] is not None:
            th, pulse = mem["tlearn"]
            mem["tlearn"] = None
            dy = _wrap(yaw - mem["turn_yaw0"]) * _sgn(th)
            if pulse:
                mem["pgain"] = _clamp(0.5 * mem["pgain"] + 0.5 * dy, 0.03, 0.3)
            else:
                mem["tlead"] = _clamp(mem["tlead"] + 0.5 * (dy - abs(th)), 0.02, 0.35)
        if n < 7:
            return _out(0, 0, 0.6)
        got = mem["est_clean"] and mem["last_good"] >= mem["m_t0"] + 0.5
        if not got:
            mem["mfail"] += 1
            if mem["mfail"] >= 3:
                mem["mfail"] = 0
                mem["search_dir"] = _sgn(l)
                mem["est"] = None
                mem["state"] = "SEARCH"
                return _out(0, 1.5 * mem["search_dir"], 0.45)
            if f < 0.25:
                _enter(mem, "BACKUP", t, x, y, yaw)
                return _out(-0.3, 0, 0.6)
            mem["state"] = "APPROACH"
            mem["last_seen"] = max(mem["last_seen"], t - 2.0)
            return _out(0, 0, _head_for(dist))
        mem["mfail"] = 0
        if mem["side"] is None or abs(l) > 0.02:
            mem["side"] = _sgn(l)
        err = l - mem["side"] * LAT_T
        if f < 0.19:
            _enter(mem, "BACKUP", t, x, y, yaw)
            return _out(-0.3, 0, 0.6)
        if f > 0.34:
            mem["state"] = "APPROACH"
            return _out(0, 0, _head_for(dist))
        tol = l_tol + 0.004 * min(mem["turns"], 3)
        if abs(err) > tol and mem["turns"] < 5:
            r = _start_turn(mem, f, l, t, x, y, yaw)
            if r is not None:
                return r
        mem["turns"] = 0
        mem["nudges"] = 0
        _enter(mem, "FINAL", t, x, y, yaw)
        return _out(0.2, 0, 0.6)

    # ---------------- blind walk-in on odometry ----------------
    if st == "FINAL":
        mem["cnt"] += 1
        if mem["side"] is None:
            mem["side"] = _sgn(l)
        err = l - mem["side"] * LAT_T
        if f > 0.36:
            mem["state"] = "APPROACH"
            return _out(0.2, 0, _head_for(dist))
        if abs(err) > l_tol + 0.02:
            if f >= 0.2:
                _enter(mem, "MEASURE", t, x, y, yaw)
                return _out(0, 0, 0.6)
            _enter(mem, "BACKUP", t, x, y, yaw)
            return _out(-0.3, 0, 0.6)
        if f <= mem["stop_f"]:
            mem["stop_pos"] = None if mem["nudge"] else (x, y)
            mem["state"] = "SETTLE"
            mem["n"] = 0
            return _out(0, 0, 0.0)
        if mem["cnt"] > 40:
            _enter(mem, "BACKUP", t, x, y, yaw)
            return _out(-0.3, 0, 0.6)
        wz = 0.5 * _sgn(err) if abs(err) > 0.01 else 0.0
        return _out(0.2, wz, 0.6)

    # ---------------- back up for view / room ----------------
    if st == "BACKUP":
        mem["cnt"] += 1
        fresh = mem["est_clean"] and t - mem["last_good"] < 0.4
        if (fresh and f >= 0.25 and mem["cnt"] >= 3) or mem["cnt"] > 18:
            _enter(mem, "MEASURE", t, x, y, yaw)
            return _out(0, 0, 0.6)
        return _out(-0.3, 0, 0.6)

    # ---------------- settle with level head, then kick ----------------
    if st == "SETTLE":
        mem["n"] += 1
        n = mem["n"]
        if n < 6:
            return _out(0, 0, 0.0)
        if n == 6 and mem["stop_pos"] is not None:
            h = mem["walk_yaw"]
            sp = mem["stop_pos"]
            c = (x - sp[0]) * math.cos(h) + (y - sp[1]) * math.sin(h)
            mem["coast"] = _clamp(0.5 * mem["coast"] + 0.5 * c, 0.0, 0.08)
            mem["stop_pos"] = None
        if n < 8:
            return _out(0, 0, 0.0)
        if spd > 0.05 and t - mem["last_seen"] < 1.0 and n < 14:
            return _out(0, 0, 0.0)
        side = mem["side"] if mem["side"] is not None else _sgn(l)
        err = l - side * LAT_T
        f_lo = 0.062 - (0.006 if loose else 0.0) - (0.008 if late else 0.0)
        f_hi = 0.106 + (0.006 if loose else 0.0) + (0.01 if late else 0.0)
        if f_lo <= f <= f_hi and abs(err) <= l_tol + 0.004:
            mem["kicks"] += 1
            mem["state"] = "KICKING"
            mem["kick_t"] = t
            mem["kick_seen"] = False
            return _out(0, 0, 0.0, "left" if side > 0 else "right")
        mem["retries"] += 1
        lat_ok = abs(err) <= l_tol + 0.01
        if lat_ok and f_hi < f < 0.2 and mem["nudges"] < 2:
            mem["nudges"] += 1
            _enter(mem, "FINAL", t, x, y, yaw)
            mem["nudge"] = True
            mem["stop_f"] = min(FT + 0.5 * mem["coast"], f - 0.012)
            return _out(0.2, 0, 0.6)
        _enter(mem, "BACKUP", t, x, y, yaw)
        return _out(-0.3, 0, 0.6)

    mem["state"] = "SEARCH"
    return _out(0, 1.5 * mem["search_dir"], 0.3)
