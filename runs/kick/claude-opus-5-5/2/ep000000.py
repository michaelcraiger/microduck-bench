import math


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _minmag(v, m):
    if v == 0:
        return 0.0
    if abs(v) < m:
        return m if v > 0 else -m
    return v


# Kick geometry (trunk frame): ball ~0.08 m ahead, ~0.042 m to the kicking side
KICK_F = 0.08
KICK_L = 0.042
KICK_BEARING = math.atan2(KICK_L, KICK_F)
KICK_DIST = math.hypot(KICK_F, KICK_L)


def _in_zone(bf, bl, side):
    if bf is None or bl is None or side == 0:
        return False
    if not (0.062 <= bf <= 0.098):
        return False
    s = bl * side
    return 0.022 <= s <= 0.062


def act(obs, mem):
    t = obs.get("time_s", 0.0) or 0.0
    out = {"vx": 0.0, "wz": 0.0, "head_down": 0.0, "kick": None}

    st = mem.setdefault("state", "search")
    mem.setdefault("side", 0)
    mem.setdefault("tick", 0)
    mem["tick"] += 1

    if obs.get("kicking"):
        mem["state"] = "postkick"
        mem["t_state"] = t
        return out

    bf = obs.get("ball_forward_m")
    bl = obs.get("ball_left_m")
    age = obs.get("ball_age_s")
    vis = bool(obs.get("ball_visible"))
    spd = obs.get("ball_speed_mps")
    known = bf is not None and bl is not None and age is not None
    dist = math.hypot(bf, bl) if known else None
    bearing = math.atan2(bl, bf) if known else 0.0

    def go(state):
        mem["state"] = state
        mem["t_state"] = t

    if "t_state" not in mem:
        mem["t_state"] = t
    t_in = t - mem["t_state"]

    # ---------------- DONE ----------------
    if st == "done":
        out["head_down"] = 0.3
        return out

    # ---------------- POST KICK ----------------
    if st == "postkick":
        out["head_down"] = 0.4
        if t_in < 2.0:
            return out
        if vis and dist is not None and dist > 0.35:
            go("done")
            return out
        mem["side"] = 0
        if known and age < 3.0:
            go("approach")
        else:
            go("search")
        return out

    # ---------------- SEARCH ----------------
    if st == "search":
        if vis and known:
            go("approach")
            st = "approach"
        else:
            mem.setdefault("search_start", t)
            ts = t - mem["search_start"]
            # alternate head tilt every ~full rotation
            phase = int(ts / 7.0) % 3
            out["head_down"] = (0.45, 0.25, 0.58)[phase]
            # turn toward last known side if we had a sighting
            direction = 1.0
            if known and bl < 0:
                direction = -1.0
            out["wz"] = 1.0 * direction
            out["vx"] = 0.0
            return out
    mem.pop("search_start", None)

    # ---------------- SETTLE / KICK ----------------
    if st == "settle":
        out["head_down"] = 0.0
        if not known:
            go("search")
            return out
        side = mem["side"]
        if t_in < 1.2:
            return out
        if not _in_zone(bf, bl, side):
            go("approach")
            return out
        if spd is not None and spd > 0.03:
            return out  # wait for ball to be still
        out["kick"] = "left" if side > 0 else "right"
        return out

    # ---------------- APPROACH ----------------
    if not known:
        go("search")
        return out

    # lost the ball while still far -> search again
    if age > 4.0 and dist > 0.25:
        go("search")
        out["wz"] = 1.0 if bl >= 0 else -1.0
        out["head_down"] = 0.4
        return out
    if age > 12.0:
        go("search")
        return out

    # head: look further down as we get closer
    if dist > 0.6:
        out["head_down"] = 0.25
    elif dist > 0.35:
        out["head_down"] = 0.42
    else:
        out["head_down"] = 0.6

    # ball rolling: stop and wait if near
    if spd is not None and spd > 0.08 and dist < 0.4:
        return out

    # choose kicking foot when getting close (with hysteresis)
    if dist < 0.35:
        if mem["side"] == 0:
            mem["side"] = 1 if bl >= 0 else -1
    elif dist > 0.5:
        mem["side"] = 0
    side = mem["side"]

    if _in_zone(bf, bl, side):
        go("settle")
        out["head_down"] = 0.0
        return out

    if dist >= 0.2:
        # coarse approach
        tb = math.atan2(side * KICK_L, bf) if side != 0 else 0.0
        eb = bearing - tb
        eb = math.atan2(math.sin(eb), math.cos(eb))
        if abs(eb) > 0.6:
            out["vx"] = 0.0
            out["wz"] = _minmag(_clamp(1.8 * eb, -1.2, 1.2), 0.5)
        else:
            v = _clamp(0.45 * (dist - KICK_DIST), 0.1, 0.25)
            v *= max(0.4, math.cos(eb))
            out["vx"] = max(v, 0.1)
            out["wz"] = _clamp(1.8 * eb, -1.0, 1.0)
            if abs(out["wz"]) < 0.15:
                out["wz"] = 0.0
        return out

    # fine alignment (dist < 0.2): pulsed commands, one axis at a time
    if side == 0:
        side = 1 if bl >= 0 else -1
        mem["side"] = side
    pause = (mem["tick"] % 2 == 0)
    if pause:
        return out

    tb = side * KICK_BEARING
    eb = bearing - tb
    eb = math.atan2(math.sin(eb), math.cos(eb))
    ed = dist - KICK_DIST

    if bf < 0.045:
        # too close / ball beside feet: back off
        out["vx"] = -0.1
        return out
    if abs(eb) > 0.12:
        out["wz"] = _minmag(_clamp(1.5 * eb, -0.8, 0.8), 0.45)
        return out
    if abs(ed) > 0.012:
        out["vx"] = 0.1 if ed > 0 else -0.1
        return out
    # geometry says close enough even if zone test marginally failed
    go("settle")
    out["head_down"] = 0.0
    return out
