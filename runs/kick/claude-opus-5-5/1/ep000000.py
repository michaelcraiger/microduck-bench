import math


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _sgn(v):
    return 1.0 if v >= 0 else -1.0


FWD_T = 0.08      # desired ball forward distance at kick
LAT_T = 0.042     # desired |ball_left| at kick (sign chosen by foot)


def _cmd(vx=0.0, wz=0.0, head=0.3, kick=None):
    return {"vx": _clamp(vx, -0.3, 0.3), "wz": _clamp(wz, -1.5, 1.5),
            "head_down": _clamp(head, 0.0, 0.6), "kick": kick}


def _head_for(dist):
    # look roughly at the ball; camera ~0.2 m high
    return _clamp(math.atan2(0.18, max(dist, 0.05)) - 0.08, 0.05, 0.6)


def act(obs, mem):
    t = obs.get("time_s", 0.0) or 0.0
    if "state" not in mem:
        mem.update(state="SEARCH", t0=t, side=None, tick=0, pulse=0,
                   align_t=None, search_dir=1.0, post_t=None, kicks=0)
    mem["tick"] += 1

    vis = bool(obs.get("ball_visible"))
    f = obs.get("ball_forward_m")
    l = obs.get("ball_left_m")
    age = obs.get("ball_age_s")
    spd = obs.get("ball_speed_mps") or 0.0
    known = f is not None and l is not None
    dist = math.hypot(f, l) if known else None

    # ---------------- kicking in progress ----------------
    if obs.get("kicking"):
        mem["state"] = "KICKING"
        return _cmd(0, 0, 0.0)
    if mem["state"] == "KICKING":
        mem["state"] = "POST"
        mem["post_t"] = t

    st = mem["state"]

    # ---------------- done: stand still ----------------
    if st == "DONE":
        return _cmd(0, 0, 0.3)

    # ---------------- after a kick: check result ----------------
    if st == "POST":
        el = t - mem["post_t"]
        if el < 1.0:
            return _cmd(0, 0, 0.45)
        if vis and known and el > 1.0:
            if dist > 0.30 or spd > 0.15:
                mem["state"] = "DONE"
                return _cmd(0, 0, 0.3)
            if spd < 0.05:
                mem["state"] = "APPROACH"
                mem["side"] = None
                return _cmd(0, 0, _head_for(dist))
        if el < 2.6:
            return _cmd(-0.13, 0, 0.6)   # back up to see a ball under the beak
        if el < 4.5:
            return _cmd(0, 0.8 * mem["search_dir"], 0.3)
        mem["state"] = "DONE"
        return _cmd(0, 0, 0.3)

    # ---------------- search ----------------
    fresh = known and age is not None and (age < 2.5 or (age < 6.0 and dist < 0.35))
    if st == "SEARCH":
        if vis and known:
            mem["state"] = "APPROACH"
            st = "APPROACH"
        else:
            if known:
                mem["search_dir"] = _sgn(l)
            phase = int(t / 1.6) % 3
            head = (0.15, 0.35, 0.55)[phase]
            return _cmd(0, 0.85 * mem["search_dir"], head)

    if not fresh:
        if st in ("APPROACH",):
            mem["search_dir"] = _sgn(l) if known else mem["search_dir"]
            mem["state"] = "SEARCH"
            return _cmd(0, 0.85 * mem["search_dir"], 0.3)
        # in ALIGN/SETTLE: ball probably under beak; back off to re-see it
        if age is not None and age > 8.0:
            mem["state"] = "APPROACH"
            return _cmd(-0.13, 0, 0.6)

    # choose kicking foot (locked once close)
    if mem["side"] is None or dist > 0.55:
        mem["side"] = _sgn(l)
    side = mem["side"]
    lat_t = side * LAT_T

    # loosen tolerances if aligning takes long / time running out
    if mem["align_t"] is None:
        loos = 0.0
    else:
        loos = _clamp((t - mem["align_t"] - 15.0) / 20.0, 0.0, 1.0)
    if t - mem["t0"] > 48.0:
        loos = 1.0
    f_lo, f_hi = 0.065 - 0.005 * loos, 0.098 + 0.004 * loos
    l_tol = 0.014 + 0.008 * loos

    # ---------------- approach ----------------
    if st == "APPROACH":
        if dist <= 0.30:
            mem["state"] = "ALIGN"
            mem["align_t"] = mem["align_t"] or t
            mem["pulse"] = 0
            st = "ALIGN"
        else:
            # steer toward a point offset laterally so ball ends at kick side
            bearing = math.atan2(l - lat_t * min(1.0, 0.3 / dist), f)
            wz = _clamp(2.0 * bearing, -1.0, 1.0)
            if abs(bearing) > 0.08 and abs(wz) < 0.35:
                wz = 0.35 * _sgn(bearing)
            if abs(bearing) < 0.08:
                wz = 0.0
            if abs(bearing) < 0.3:
                vx = 0.25
            elif abs(bearing) < 0.6:
                vx = 0.1
            else:
                vx = 0.0
            vx = min(vx, 0.12 + 0.8 * (dist - 0.30))
            if spd > 0.15:
                vx = min(vx, 0.1)
            return _cmd(vx, wz, _head_for(dist))

    # ---------------- fine alignment ----------------
    if st == "ALIGN":
        if dist > 0.42:
            mem["state"] = "APPROACH"
            return _cmd(0, 0, _head_for(dist))
        head = _head_for(dist)
        err_f = f - FWD_T
        err_l = l - lat_t

        if f_lo <= f <= f_hi and abs(err_l) <= l_tol:
            mem["state"] = "SETTLE"
            mem["settle_n"] = 0
            return _cmd(0, 0, 0.6)

        # pulsed control: act 2 ticks, pause 2 ticks to let gait settle/observe
        mem["pulse"] = (mem["pulse"] + 1) % 4
        if mem["pulse"] >= 2 and f < 0.2:
            return _cmd(0, 0, head)

        if f < 0.05:
            return _cmd(-0.13, 0, 0.6)

        ang = math.atan2(err_l, max(f, 0.1))
        if abs(err_l) > l_tol:
            if f < 0.13 and abs(err_l) > 0.025:
                # too close to fix laterally by turning: back up for room
                return _cmd(-0.13, 0, 0.6)
            wz = _sgn(ang) * _clamp(2.0 * abs(ang), 0.4, 0.8)
            if err_f > 0.08 and abs(ang) < 0.25:
                return _cmd(0.1, wz, head)
            return _cmd(0, wz, head)

        # lateral ok: creep forward / back
        if err_f > 0:
            vx = 0.1 if err_f < 0.08 else 0.13
            return _cmd(vx, 0, head)
        return _cmd(-0.11, 0, 0.6)

    # ---------------- settle, then kick ----------------
    if st == "SETTLE":
        mem["settle_n"] += 1
        n = mem["settle_n"]
        if spd > 0.06:
            mem["settle_n"] = 0
            return _cmd(0, 0, 0.6)
        if n <= 4:
            return _cmd(0, 0, 0.6)      # look down, refresh estimate
        if n == 5:
            err_l = l - lat_t
            if not (f_lo - 0.005 <= f <= f_hi + 0.005 and abs(err_l) <= l_tol + 0.006):
                mem["state"] = "ALIGN"
                mem["pulse"] = 0
                return _cmd(0, 0, 0.6)
        if n < 10:
            return _cmd(0, 0, 0.0)      # level head, stand still
        mem["state"] = "KICKING"
        mem["kicks"] += 1
        return _cmd(0, 0, 0.0, "left" if side > 0 else "right")

    mem["state"] = "SEARCH"
    return _cmd(0, 0.85 * mem["search_dir"], 0.3)
