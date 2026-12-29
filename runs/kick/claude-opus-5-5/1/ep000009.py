import math

# Why version 2 failed or only just succeeded, from its traces:
# 1. When the beak partly hides a nearby ball, the camera reads it as much farther
#    away (1.05, 1.30, 2.43 m readings for a ball ~0.2-0.3 m away, mostly with the
#    head level or just after head moves). In V2 attempt 2, a level-head sighting
#    during SETTLE moved the estimate to 0.21 m. NUDGE then sent vx 0.2 for 3 ticks,
#    which does nothing, so it looped NUDGE -> SETTLE for 100 s.
#    Fix: reject sightings of a near ball taken with the head up, reject sightings
#    that are implausibly high in the image, and reject sudden jumps (unless they
#    persist). Treat occluded near readings only as an upper bound on distance.
# 2. Both successful kicks were marginal (0.30-0.31 m). The robot walked blind
#    into the ball, its readings rose 0.16 -> 0.19 m (it was pushing the ball),
#    and it kicked with the ball jammed against the foot.
#    Fix: stop at about 0.27 m, where readings are reliable, and stand still to
#    measure. Fix large lateral errors with turn pulses, learning the turn rate
#    from odometry. Then walk a measured distance on odometry, steering out small
#    lateral errors and learning the stopping coast. Level the head, settle, kick.
# 3. Every state is bounded by counters, so nothing can loop forever. Tolerances
#    loosen late in the attempt. After a kick that does not finish the task, the
#    target distance changes for the next try.

CAM_H = 0.165
FT = 0.085
LAT_T = 0.042
FADJ_CYCLE = (0.0, -0.018, 0.015, -0.03)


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
    dep = math.atan2(CAM_H, fo) - head      # how far below image centre
    if dep < -0.33:
        return                               # implausibly high: bogus
    clean = fo >= 0.2 and dep <= 0.12
    w = _to_world(fo, lo, x, y, yaw)
    est = mem["est"]
    if est is not None:
        fe, le = _to_rel(est, x, y, yaw)
        de = math.hypot(fe, le)
        if head < 0.3 and de < 0.45:
            return                           # near ball, head up: beak hides it
        jump = math.hypot(w[0] - est[0], w[1] - est[1])
        if mem["est_clean"] and jump > 0.2 and t - mem["last_good"] < 3.0:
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
            le2 = 0.7 * le + 0.3 * lo
            fe2 = min(fe, fo) if fo < 0.2 else fo
            mem["est"] = _to_world(fe2, le2, x, y, yaw)
            if fo >= 0.2:
                mem["est_clean"] = False
        mem["last_seen"] = t
    else:
        if clean:
            mem["est"] = w
            mem["est_clean"] = True
            mem["last_good"] = t
        elif fo < 0.2:
            mem["est"] = _to_world(max(fo - 0.05, 0.06), lo, x, y, yaw)
            mem["est_clean"] = False
        else:
            mem["est"] = w
            mem["est_clean"] = False
        mem["last_seen"] = t


def _enter(mem, st, t, x, y, yaw):
    mem["state"] = st
    mem["n"] = 0
    mem["cnt"] = 0
    if st == "MEASURE":
        mem["m_t0"] = t
    if st in ("WALKIN", "NUDGE"):
        mem["walk_start"] = (x, y)
        mem["walk_yaw"] = yaw
        mem["p_chk"] = 0.0
    if st == "BACKUP":
        mem["nudges"] = 0


def act(obs, mem):
    t = obs.get("time_s") or 0.0
    x = obs.get("x_m") or 0.0
    y = obs.get("y_m") or 0.0
    yaw = obs.get("yaw_rad") or 0.0
    if "state" not in mem:
        mem.update(state="SEARCH", t0=t, tick=0, est=None, est_clean=False,
                   last_seen=-99.0, last_good=-99.0, rej=[], side=None,
                   search_dir=1.0, coast=0.035, turn_rate=0.12, turn_k=0,
                   turn_dir=1.0, turn_yaw0=0.0, fadj=0.0, n=0, cnt=0,
                   m_t0=t, mfail=0, turns=0, nudges=0, retries=0, kicks=0,
                   vwalk=0.2, walk_start=(x, y), walk_yaw=yaw, p_chk=0.0,
                   stop_pos=None, kick_pos=None, post_t=0.0, last_head=0.3)
    mem["tick"] += 1
    elapsed = t - mem["t0"]
    spd = obs.get("ball_speed_mps") or 0.0

    # ---------------- kick in progress ----------------
    if obs.get("kicking"):
        mem["state"] = "KICKING"
        mem["last_head"] = 0.0
        return _out(0, 0, 0.0)
    if mem["state"] == "KICKING":
        mem["state"] = "POST"
        mem["post_t"] = t
        mem["est"] = None
        mem["est_clean"] = False
        mem["last_good"] = -99.0
        mem["rej"] = []
        mem["fadj"] = FADJ_CYCLE[mem["kicks"] % len(FADJ_CYCLE)]

    _sight(obs, mem, x, y, yaw, t)
    res = _decide(obs, mem, t, x, y, yaw, elapsed, spd)
    mem["last_head"] = res["head_down"]
    return res


def _decide(obs, mem, t, x, y, yaw, elapsed, spd):
    st = mem["state"]
    est = mem["est"]
    f = l = dist = None
    if est is not None:
        f, l = _to_rel(est, x, y, yaw)
        dist = math.hypot(f, l)

    loose = elapsed > 42.0 or mem["retries"] >= 4
    late = elapsed > 53.0
    l_tol = 0.016 + (0.006 if loose else 0.0) + (0.006 if late else 0.0)

    if est is None and st not in ("SEARCH", "POST"):
        mem["state"] = st = "SEARCH"

    # ---------------- after a kick that did not end the task ----------------
    if st == "POST":
        el = t - mem["post_t"]
        if el < 1.0:
            return _out(0, 0, 0.45)
        if est is not None and mem["est_clean"] and t - mem["last_good"] < 0.3:
            if spd > 0.08 and el < 4.0:
                return _out(0, 0, _head_for(dist))
            mem["side"] = None
            mem["state"] = st = "APPROACH"
        elif el < 3.6:
            return _out(-0.3, 0, 0.5)
        else:
            mem["est"] = None
            mem["state"] = st = "SEARCH"

    # ---------------- search ----------------
    if st == "SEARCH":
        if est is not None and mem["last_seen"] == t:
            mem["side"] = None
            mem["state"] = st = "APPROACH"
        else:
            head = (0.22, 0.45)[(mem["tick"] // 8) % 2]
            return _out(0, 1.5 * mem["search_dir"], head)

    # ---------------- approach ----------------
    if st == "APPROACH":
        if t - mem["last_seen"] > 4.0:
            mem["search_dir"] = _sgn(l)
            mem["est"] = None
            mem["state"] = "SEARCH"
            return _out(0, 1.5 * mem["search_dir"], 0.3)
        if mem["side"] is None or dist > 0.45:
            mem["side"] = _sgn(l)
        lat_t = mem["side"] * LAT_T
        if 0.12 < f <= 0.31 and dist <= 0.38 and mem["est_clean"]:
            mem["mfail"] = 0
            _enter(mem, "MEASURE", t, x, y, yaw)
            return _out(0, 0, 0.6)
        if 0.05 < f < 0.2 and abs(l) < 0.15:
            _enter(mem, "BACKUP", t, x, y, yaw)
            return _out(-0.3, 0, 0.6)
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
        vx = 0.25 if dist > 0.5 else (0.2 if dist > 0.38 else 0.17)
        return _out(vx, wz, head)

    # ---------------- stand still and measure precisely ----------------
    if st == "MEASURE":
        mem["n"] += 1
        n = mem["n"]
        if n == 5 and mem["turn_k"]:
            dyaw = abs(_wrap(yaw - mem["turn_yaw0"]))
            mem["turn_rate"] = _clamp(
                0.5 * mem["turn_rate"] + 0.5 * dyaw / mem["turn_k"], 0.03, 0.3)
            mem["turn_k"] = 0
        if n < 9:
            return _out(0, 0, 0.6)
        got = mem["last_good"] >= mem["m_t0"] + 0.7 and mem["est_clean"]
        if not got:
            mem["mfail"] += 1
            if mem["mfail"] >= 3:
                mem["search_dir"] = _sgn(l)
                mem["est"] = None
                mem["mfail"] = 0
                mem["state"] = "SEARCH"
                return _out(0, 1.5 * mem["search_dir"], 0.3)
            if f < 0.3:
                _enter(mem, "BACKUP", t, x, y, yaw)
                return _out(-0.3, 0, 0.6)
            mem["state"] = "APPROACH"
            mem["last_seen"] = max(mem["last_seen"], t - 2.0)
            return _out(0, 0, _head_for(dist))
        mem["mfail"] = 0
        if mem["side"] is None or abs(l) > 0.015:
            mem["side"] = _sgn(l)
        err = l - mem["side"] * LAT_T
        if f < 0.2:
            _enter(mem, "BACKUP", t, x, y, yaw)
            return _out(-0.3, 0, 0.6)
        if f > 0.37:
            mem["state"] = "APPROACH"
            return _out(0, 0, _head_for(dist))
        big = 0.03 if mem["turns"] < 4 else 0.05
        if late:
            big = 0.05
        if abs(err) > big:
            theta = abs(err) / max(f, 0.15)
            k = int(round(theta / mem["turn_rate"]))
            k = max(1, min(6, k))
            mem["turns"] += 1
            mem["turn_k"] = k
            mem["turn_dir"] = _sgn(err)
            mem["turn_yaw0"] = yaw
            _enter(mem, "TURN", t, x, y, yaw)
            mem["cnt"] = 1
            return _out(0, 1.5 * mem["turn_dir"], 0.6)
        mem["turns"] = 0
        mem["nudges"] = 0
        _enter(mem, "WALKIN", t, x, y, yaw)
        return _out(mem["vwalk"], 0, 0.6)

    # ---------------- turn pulse ----------------
    if st == "TURN":
        mem["cnt"] += 1
        if mem["cnt"] <= mem["turn_k"]:
            return _out(0, 1.5 * mem["turn_dir"], 0.6)
        _enter(mem, "MEASURE", t, x, y, yaw)
        return _out(0, 0, 0.6)

    # ---------------- measured blind walk-in ----------------
    if st == "WALKIN":
        mem["cnt"] += 1
        stop_f = FT + mem["fadj"] + mem["coast"]
        if f <= stop_f or mem["cnt"] > 30:
            mem["stop_pos"] = (x, y)
            _enter(mem, "SETTLE", t, x, y, yaw)
            return _out(0, 0, 0.0)
        h = mem["walk_yaw"]
        sx, sy = mem["walk_start"]
        p = (x - sx) * math.cos(h) + (y - sy) * math.sin(h)
        if mem["cnt"] % 8 == 0:
            if p - mem["p_chk"] < 0.012 and mem["vwalk"] < 0.28:
                mem["vwalk"] = min(0.28, mem["vwalk"] + 0.03)
            mem["p_chk"] = p
        err = l - mem["side"] * LAT_T
        wz = 0.5 * _sgn(err) if abs(err) > 0.008 else 0.0
        return _out(mem["vwalk"], wz, 0.6)

    # ---------------- short nudge forward ----------------
    if st == "NUDGE":
        mem["cnt"] += 1
        if mem["cnt"] <= 2:
            return _out(0.24, 0, 0.0)
        mem["stop_pos"] = None
        _enter(mem, "SETTLE", t, x, y, yaw)
        return _out(0, 0, 0.0)

    # ---------------- back up for room / view ----------------
    if st == "BACKUP":
        mem["cnt"] += 1
        if (f >= 0.27 and mem["cnt"] >= 3) or mem["cnt"] > 14:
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
        if n < 7:
            return _out(0, 0, 0.0)
        side = mem["side"] if mem["side"] is not None else _sgn(l)
        err = l - side * LAT_T
        f_lo = 0.062 - (0.007 if loose else 0.0) - (0.01 if late else 0.0)
        f_hi = 0.108 + (0.007 if loose else 0.0) + (0.012 if late else 0.0)
        if f_lo <= f <= f_hi and abs(err) <= l_tol + 0.004:
            mem["kick_pos"] = est
            mem["kicks"] += 1
            mem["state"] = "KICKING"
            return _out(0, 0, 0.0, "left" if side > 0 else "right")
        mem["retries"] += 1
        lat_ok = abs(err) <= l_tol + 0.008
        if lat_ok and f_hi < f <= f_hi + 0.03 and mem["nudges"] < 2:
            mem["nudges"] += 1
            _enter(mem, "NUDGE", t, x, y, yaw)
            mem["cnt"] = 1
            return _out(0.24, 0, 0.0)
        if lat_ok and f > f_hi + 0.03 and f < 0.3:
            _enter(mem, "WALKIN", t, x, y, yaw)
            return _out(mem["vwalk"], 0, 0.6)
        _enter(mem, "BACKUP", t, x, y, yaw)
        return _out(-0.3, 0, 0.6)

    mem["state"] = "SEARCH"
    return _out(0, 1.5 * mem["search_dir"], 0.3)
