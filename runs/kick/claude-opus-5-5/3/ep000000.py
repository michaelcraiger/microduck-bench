import math


def _clamp(v, a, b):
    return a if v < a else (b if v > b else v)


def _minmag(v, m):
    if v == 0:
        return 0.0
    if abs(v) < m:
        return m if v > 0 else -m
    return v


def _world(obs, bf, bl):
    c = math.cos(obs["yaw_rad"])
    s = math.sin(obs["yaw_rad"])
    return (obs["x_m"] + c * bf - s * bl, obs["y_m"] + s * bf + c * bl)


KICK_F = 0.08
KICK_L = 0.042


def act(obs, mem):
    t = obs["time_s"]
    if "state" not in mem:
        mem["state"] = "search"
        mem["ts"] = t
        mem["side"] = None
        mem["kick_pos"] = None
        mem["turn_dir"] = 1.0
        mem["seen_cnt"] = 0

    out = {"vx": 0.0, "wz": 0.0, "head_down": 0.3, "kick": None}

    if obs.get("kicking"):
        if mem["state"] != "post":
            mem["state"] = "post"
        mem["ts"] = t
        out["head_down"] = 0.0
        return out

    bf = obs.get("ball_forward_m")
    bl = obs.get("ball_left_m")
    age = obs.get("ball_age_s")
    vis = bool(obs.get("ball_visible"))
    spd = obs.get("ball_speed_mps")
    have = bf is not None and bl is not None and age is not None
    d = math.hypot(bf, bl) if have else None
    fresh = have and age < 0.5

    def goto(st):
        mem["state"] = st
        mem["ts"] = t
        mem["seen_cnt"] = 0

    # Success check: ball moved far from where it was at kick time
    if mem["kick_pos"] is not None and fresh and mem["state"] != "done":
        wx, wy = _world(obs, bf, bl)
        kx, ky = mem["kick_pos"]
        if math.hypot(wx - kx, wy - ky) > 0.35:
            goto("done")

    st = mem["state"]
    el_t = t - mem["ts"]

    if st == "done":
        out["head_down"] = 0.3
        return out

    if st == "post":
        out["head_down"] = 0.35 if int(el_t / 1.5) % 2 == 0 else 0.55
        if el_t < 1.0:
            return out
        if fresh and vis:
            wx, wy = _world(obs, bf, bl)
            kx, ky = mem["kick_pos"] if mem["kick_pos"] else (wx, wy)
            if math.hypot(wx - kx, wy - ky) > 0.3:
                goto("done")
                return out
            if spd is None or spd < 0.05:
                mem["side"] = None
                goto("approach")
            return out
        if el_t > 4.0:
            goto("search")
        return out

    if st == "search":
        if vis and fresh:
            mem["seen_cnt"] += 1
            if mem["seen_cnt"] >= 1:
                goto("approach")
                return out
        if have and age < 20 and el_t < 0.2:
            mem["turn_dir"] = 1.0 if math.atan2(bl, bf) >= 0 else -1.0
        # cycle head tilt to cover near and far ranges while turning
        phase = int(el_t / 2.0) % 3
        out["head_down"] = (0.15, 0.35, 0.55)[phase]
        out["wz"] = 0.8 * mem["turn_dir"]
        if el_t > 40:
            mem["ts"] = t
        return out

    if st == "backoff":
        out["vx"] = -0.12
        out["head_down"] = 0.5
        if el_t > 1.5:
            goto("approach" if have and age < 10 else "search")
        return out

    if not have or age > 8.0:
        goto("search")
        return out

    if st == "approach":
        out["head_down"] = _clamp(math.atan2(0.18, max(d, 0.05)) - 0.05, 0.0, 0.6)
        if spd is not None and spd > 0.15:
            # ball rolling: wait and watch
            return out
        side = mem["side"]
        if side is None:
            side = 1.0 if bl >= 0 else -1.0
        tl = bl - side * KICK_L
        ang = math.atan2(tl, bf)
        if d < 0.32:
            goto("look")
            return out
        if abs(ang) > 0.5:
            out["wz"] = _clamp(_minmag(1.5 * ang, 0.4), -1.2, 1.2)
            out["vx"] = 0.0
        else:
            out["wz"] = _clamp(_minmag(1.8 * ang, 0.3) if abs(ang) > 0.06 else 0.0, -1.0, 1.0)
            out["vx"] = _clamp(0.25 * (1.0 - abs(ang)) * min(1.0, (d - 0.15) / 0.3 + 0.4), 0.1, 0.25)
        return out

    if st == "look":
        # stand still and refresh ball estimate with head down
        out["head_down"] = 0.55 if int(el_t / 1.5) % 2 == 0 else 0.42
        if vis and age < 0.3 and el_t > 0.6:
            mem["seen_cnt"] += 1
        if mem["seen_cnt"] >= 2 or el_t > 4.5:
            mem["side"] = 1.0 if bl >= 0 else -1.0
            goto("align")
        return out

    if st == "align":
        out["head_down"] = 0.6
        side = mem["side"] if mem["side"] is not None else (1.0 if bl >= 0 else -1.0)
        mem["side"] = side
        if el_t > 20.0:
            mem["side"] = None
            goto("backoff")
            return out
        if d > 0.45:
            goto("approach")
            return out
        lat = side * bl
        if 0.063 <= bf <= 0.097 and 0.025 <= lat <= 0.06:
            goto("stop")
            return out
        ef = bf - KICK_F
        el = bl - side * KICK_L
        if bf < 0.045 or (bf < 0.13 and abs(el) > 0.025):
            out["vx"] = -0.12
            out["wz"] = 0.0
            return out
        ang = math.atan2(el, max(ef, 0.04))
        if abs(ang) > 0.35:
            out["wz"] = _clamp(_minmag(1.3 * ang, 0.4), -0.9, 0.9)
            out["vx"] = 0.0
        else:
            out["wz"] = _clamp(_minmag(1.3 * ang, 0.3), -0.8, 0.8) if abs(ang) > 0.1 else 0.0
            out["vx"] = _clamp(0.6 * ef, 0.07, 0.15)
        return out

    if st == "stop":
        out["head_down"] = 0.0
        side = mem["side"] if mem["side"] is not None else (1.0 if bl >= 0 else -1.0)
        if el_t < 0.9:
            return out
        lat = side * bl
        still = spd is None or spd < 0.03
        if 0.056 <= bf <= 0.102 and 0.018 <= lat <= 0.066 and still:
            mem["kick_pos"] = _world(obs, bf, bl)
            out["kick"] = "left" if side > 0 else "right"
            goto("post")
            return out
        goto("align")
        return out

    goto("search")
    return out
