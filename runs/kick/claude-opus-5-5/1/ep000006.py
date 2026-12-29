import math

# Diagnosis of the earlier versions, from the traces:
# 1. Small commands do nothing. wz 0.85 in place barely turned (0.2 rad in 60 s),
#    vx 0.10 and -0.14 did nothing, and pulsed commands never got the gait going.
#    Useful values are |wz| >= ~1.2 in place, vx >= ~0.16 forward, vx = -0.3 backward.
# 2. The beak hides the lower image. Near the robot the visual distance is biased far
#    and bottoms out around 0.15-0.18 m. The robot "saw" the ball at 0.15 m while
#    walking into it and pushing it, so it is really much closer. Both earlier versions
#    waited for a sighting at 0.06-0.10 m, which can never happen, so they never kicked.
# Fix: keep my own world-frame ball estimate, updated only from reliable sightings
# (f >= 0.21 m), and dead-reckon the last ~0.15 m with odometry. Line up laterally
# while the ball is still clearly visible, then walk straight in and stop early
# (the stopping overshoot is learned). Stand still with the head level and kick.
# Back off with strong commands when out of tolerance. After a kick, check whether the
# ball moved in the world frame; if it didn't, approach and try again.

FT = 0.085          # desired ball forward distance at kick (trunk frame)
LAT_T = 0.042       # desired |ball_left| at kick
GOOD_F = 0.21       # visual sightings closer than this are biased by the beak


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _sgn(v):
    return 1.0 if v >= 0 else -1.0


def _out(vx=0.0, wz=0.0, head=0.3, kick=None):
    return {"vx": _clamp(vx, -0.3, 0.3), "wz": _clamp(wz, -1.5, 1.5),
            "head_down": _clamp(head, 0.0, 0.6), "kick": kick}


def _head_for(d):
    return _clamp(math.atan2(0.17, max(d, 0.05)) - 0.06, 0.05, 0.6)


def _to_world(f, l, x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return (x + f * c - l * s, y + f * s + l * c)


def _to_rel(bx, by, x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = bx - x, by - y
    return (dx * c + dy * s, -dx * s + dy * c)


def act(obs, mem):
    t = obs.get("time_s", 0.0) or 0.0
    x = obs.get("x_m") or 0.0
    y = obs.get("y_m") or 0.0
    yaw = obs.get("yaw_rad") or 0.0
    if "state" not in mem:
        mem.update(state="SEARCH", t0=t, tick=0, est=None, last_seen=-99.0,
                   last_good=-99.0, side=None, search_dir=1.0, overshoot=0.035,
                   f_at_stop=None, n=0, cnt=0, kick_pos=None, post_t=0.0,
                   prog=[], vfin=0.18, retries=0)
    mem["tick"] += 1
    elapsed = t - mem["t0"]

    vis = bool(obs.get("ball_visible"))
    fo = obs.get("ball_forward_m")
    lo = obs.get("ball_left_m")
    spd = obs.get("ball_speed_mps") or 0.0

    # ---------------- kick in progress ----------------
    if obs.get("kicking"):
        if mem["state"] != "KICKING":
            mem["state"] = "KICKING"
        return _out(0, 0, 0.0)
    if mem["state"] == "KICKING":
        mem["state"] = "POST"
        mem["post_t"] = t
        mem["est"] = None
        mem["last_good"] = -99.0

    # ---------------- update ball estimate ----------------
    if vis and fo is not None and lo is not None:
        mem["last_seen"] = t
        if fo >= GOOD_F:
            mem["est"] = _to_world(fo, lo, x, y, yaw)
            mem["last_good"] = t
        elif mem["est"] is None:
            mem["est"] = _to_world(max(fo - 0.04, 0.05), lo, x, y, yaw)
        else:
            fe, le = _to_rel(mem["est"][0], mem["est"][1], x, y, yaw)
            le = 0.7 * le + 0.3 * lo
            if fe > fo + 0.05:
                fe = fo - 0.03
            mem["est"] = _to_world(fe, le, x, y, yaw)

    st = mem["state"]
    if st == "DONE":
        return _out(0, 0, 0.3)

    est = mem["est"]
    if est is not None:
        f, l = _to_rel(est[0], est[1], x, y, yaw)
        dist = math.hypot(f, l)
    else:
        f = l = dist = None

    # ---------------- after a kick ----------------
    if st == "POST":
        el = t - mem["post_t"]
        kp = mem["kick_pos"]
        if est is not None and t - mem["last_good"] < 0.3 and kp is not None:
            moved = math.hypot(est[0] - kp[0], est[1] - kp[1])
            if moved > 0.33:
                mem["state"] = "DONE"
                return _out(0, 0, 0.3)
            if spd > 0.08:
                return _out(0, 0, _head_for(dist))     # still rolling: watch it
            if el > 1.0:
                mem["state"] = "APPROACH"
                mem["side"] = None
                st = "APPROACH"
        if st == "POST":
            if el < 1.0:
                return _out(0, 0, 0.45)
            if el < 3.4:
                return _out(-0.3, 0, 0.5)              # back up to re-see the ball
            mem["state"] = "SEARCH"
            st = "SEARCH"

    # ---------------- lost? ----------------
    if st == "APPROACH" and (est is None or (t - mem["last_seen"] > 5.0)):
        if l is not None:
            mem["search_dir"] = _sgn(l)
        mem["est"] = None
        est = None
        mem["state"] = "SEARCH"
        st = "SEARCH"
    if st in ("FINAL", "SETTLE", "NUDGE", "BACKSMALL", "BACKOFF") and est is None:
        mem["state"] = "SEARCH"
        st = "SEARCH"

    # ---------------- search ----------------
    if st == "SEARCH":
        if vis and est is not None:
            mem["state"] = "APPROACH"
            st = "APPROACH"
        else:
            head = (0.2, 0.45)[(mem["tick"] // 8) % 2]
            return _out(0, 1.5 * mem["search_dir"], head)

    # ---------------- foot choice and tolerances ----------------
    if mem["side"] is None or dist > 0.45:
        mem["side"] = _sgn(l)
    side = mem["side"]
    lat_t = side * LAT_T
    err_l = l - lat_t
    loose = elapsed > 40.0 or mem["retries"] >= 3
    l_tol = 0.028 if loose else 0.02

    # ---------------- approach (ball still visible) ----------------
    if st == "APPROACH":
        if f <= 0.27 and abs(err_l) <= l_tol and f > 0.0:
            mem["state"] = "FINAL"
            mem["prog"] = []
            mem["vfin"] = 0.18
            st = "FINAL"
        elif f <= 0.20 and abs(err_l) > l_tol + 0.008:
            mem["state"] = "BACKOFF"
            mem["cnt"] = 0
            st = "BACKOFF"
        else:
            scale = min(1.0, 0.35 / max(dist, 0.05))
            b = math.atan2(l - lat_t * scale, max(f, 0.05))
            head = _head_for(dist)
            if abs(b) > 0.55 or f < 0.05:
                return _out(0, 1.4 * _sgn(b), head)
            wz = _clamp(2.5 * b, -1.2, 1.2)
            if abs(b) < 0.04:
                wz = 0.0
            elif abs(wz) < 0.45:
                wz = 0.45 * _sgn(b)
            vx = 0.25 if dist > 0.5 else (0.2 if dist > 0.33 else 0.17)
            return _out(vx, wz, head)

    # ---------------- back off to regain view / room ----------------
    if st == "BACKOFF":
        mem["cnt"] += 1
        if f >= 0.33 or mem["cnt"] > 14:
            mem["state"] = "APPROACH"
            mem["last_seen"] = max(mem["last_seen"], t - 2.0)
            mem["retries"] += 1
            return _out(0, 0, _head_for(dist))
        wz = 0.0
        if abs(err_l) > 0.03 and f > 0.15:
            wz = 0.6 * _sgn(err_l)
        return _out(-0.3, wz, 0.5)

    # ---------------- blind final walk-in on odometry ----------------
    if st == "FINAL":
        if f > 0.33:
            mem["state"] = "APPROACH"
            return _out(0.17, 0, _head_for(dist))
        if abs(err_l) > l_tol + 0.015:
            mem["state"] = "BACKOFF"
            mem["cnt"] = 0
            return _out(-0.3, 0, 0.5)
        stop_at = FT + mem["overshoot"]
        if f <= stop_at:
            mem["state"] = "SETTLE"
            mem["n"] = 0
            mem["f_at_stop"] = f
            return _out(0, 0, 0.0)
        p = mem["prog"]
        p.append(f)
        if len(p) > 7:
            p.pop(0)
            if p[0] - p[-1] < 0.01 and mem["vfin"] < 0.26:
                mem["vfin"] += 0.04
                mem["prog"] = []
        wz = 0.0
        if abs(err_l) > 0.012:
            wz = 0.5 * _sgn(err_l)
        return _out(mem["vfin"], wz, 0.6)

    # ---------------- small corrections ----------------
    if st == "NUDGE":
        mem["cnt"] += 1
        if mem["cnt"] <= 3 and f > FT + 0.01:
            return _out(0.2, 0, 0.0)
        mem["state"] = "SETTLE"
        mem["n"] = 0
        mem["f_at_stop"] = None
        return _out(0, 0, 0.0)

    if st == "BACKSMALL":
        mem["cnt"] += 1
        if mem["cnt"] <= 3 and f < FT:
            return _out(-0.3, 0, 0.0)
        mem["state"] = "SETTLE"
        mem["n"] = 0
        mem["f_at_stop"] = None
        return _out(0, 0, 0.0)

    # ---------------- settle and kick ----------------
    if st == "SETTLE":
        mem["n"] += 1
        n = mem["n"]
        if n <= 6:
            return _out(0, 0, 0.0)
        if mem["f_at_stop"] is not None:
            os_obs = mem["f_at_stop"] - f
            mem["overshoot"] = _clamp(0.5 * mem["overshoot"] + 0.5 * os_obs, 0.0, 0.08)
            mem["f_at_stop"] = None
        f_lo, f_hi = (0.055, 0.125) if loose else (0.06, 0.115)
        ok_f = f_lo <= f <= f_hi
        ok_l = abs(err_l) <= l_tol + 0.005
        if ok_f and ok_l:
            mem["state"] = "KICKING"
            mem["kick_pos"] = est
            return _out(0, 0, 0.0, "left" if side > 0 else "right")
        mem["retries"] += 1
        if not ok_l:
            mem["state"] = "BACKOFF"
            mem["cnt"] = 0
            return _out(-0.3, 0, 0.5)
        mem["cnt"] = 0
        if f > f_hi:
            mem["state"] = "NUDGE"
            return _out(0.2, 0, 0.0)
        mem["state"] = "BACKSMALL"
        return _out(-0.3, 0, 0.0)

    mem["state"] = "SEARCH"
    return _out(0, 1.5 * mem["search_dir"], 0.3)
