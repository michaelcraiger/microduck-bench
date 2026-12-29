import math


def _clamp(v, a, b):
    return a if v < a else (b if v > b else v)


def _minmag(v, m):
    if v == 0:
        return 0.0
    if abs(v) < m:
        return m if v > 0 else -m
    return v


def _wrap(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


def _world(obs, bf, bl):
    c = math.cos(obs["yaw_rad"])
    s = math.sin(obs["yaw_rad"])
    return (obs["x_m"] + c * bf - s * bl, obs["y_m"] + s * bf + c * bl)


KICK_F = 0.08
KICK_L = 0.042

# candidate (vx, |wz|) commands for turning; calibrated online
TURN_MODES = [(0.0, 1.5), (0.06, 1.5), (0.12, 1.5), (-0.1, 1.5), (0.18, 1.5), (0.0, 1.0), (0.25, 1.2)]


def _turn_cmd(mem, direction):
    vx, w = TURN_MODES[mem["tmode"]]
    return vx, w * direction


def _update_yaw(obs, mem):
    y = obs["yaw_rad"]
    if mem.get("last_yaw") is None:
        mem["last_yaw"] = y
        mem["yaw_acc"] = 0.0
        return 0.0
    dy = _wrap(y - mem["last_yaw"])
    mem["last_yaw"] = y
    mem["yaw_acc"] += dy
    return dy


def act(obs, mem):
    t = obs["time_s"]
    if "state" not in mem:
        mem["state"] = "search"
        mem["ts"] = t
        mem["side"] = None
        mem["kick_pos"] = None
        mem["turn_dir"] = 1.0
        mem["seen_cnt"] = 0
        mem["tmode"] = 0
        mem["tcal_done"] = False
        mem["tcal_t0"] = None
        mem["tcal_y0"] = 0.0
        mem["search_y0"] = 0.0
        mem["last_yaw"] = None
        mem["yaw_acc"] = 0.0
        mem["turning"] = False

    _update_yaw(obs, mem)
    out = {"vx": 0.0, "wz": 0.0, "head_down": 0.3, "kick": None}

    if obs.get("kicking"):
        mem["state"] = "post"
        mem["ts"] = t
        mem["turning"] = False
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
        if st == "search":
            mem["search_y0"] = mem["yaw_acc"]

    def turn(direction):
        # in-place-ish turn using calibrated mode; calibrate while turning
        if not mem["turning"] or mem["tcal_t0"] is None:
            mem["tcal_t0"] = t
            mem["tcal_y0"] = mem["yaw_acc"]
        mem["turning"] = True
        if not mem["tcal_done"]:
            el = t - mem["tcal_t0"]
            if el >= 2.4:
                rate = abs(mem["yaw_acc"] - mem["tcal_y0"]) / el
                if rate > 0.3:
                    mem["tcal_done"] = True
                else:
                    mem["tmode"] = (mem["tmode"] + 1) % len(TURN_MODES)
                mem["tcal_t0"] = t
                mem["tcal_y0"] = mem["yaw_acc"]
        vx, wz = _turn_cmd(mem, direction)
        return vx, wz

    def not_turning():
        mem["turning"] = False

    # success check
    if mem["kick_pos"] is not None and fresh and mem["state"] != "done":
        wx, wy = _world(obs, bf, bl)
        kx, ky = mem["kick_pos"]
        if math.hypot(wx - kx, wy - ky) > 0.35:
            goto("done")

    st = mem["state"]
    el_t = t - mem["ts"]

    if st == "done":
        not_turning()
        return out

    if st == "post":
        not_turning()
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
            not_turning()
            goto("approach")
            return out
        if el_t < 0.25 and have:
            mem["turn_dir"] = 1.0 if math.atan2(bl, bf) >= 0 else -1.0
        # one head tilt per full revolution
        turned = abs(mem["yaw_acc"] - mem["search_y0"])
        rev = int(turned / (2 * math.pi + 0.3))
        out["head_down"] = (0.3, 0.55, 0.12)[rev % 3]
        vx, wz = turn(mem["turn_dir"])
        out["vx"] = vx
        out["wz"] = wz
        return out

    if st == "backoff":
        not_turning()
        out["vx"] = -0.15
        out["head_down"] = 0.5
        if el_t > 1.5:
            goto("approach" if have and age < 10 else "search")
        return out

    if not have or age > 6.0:
        goto("search")
        return out

    if st == "approach":
        out["head_down"] = _clamp(math.atan2(0.18, max(d, 0.05)) - 0.05, 0.0, 0.6)
        if spd is not None and spd > 0.15:
            not_turning()
            return out
        side = mem["side"]
        if side is None:
            side = 1.0 if bl >= 0 else -1.0
        tl = bl - side * KICK_L
        ang = math.atan2(tl, bf)
        if d < 0.32 and abs(ang) < 0.6:
            not_turning()
            goto("look")
            return out
        if abs(ang) > 0.5:
            dirn = 1.0 if ang > 0 else -1.0
            vx, wz = turn(dirn)
            if d < 0.3 and vx > 0:
                vx = -0.08
            out["vx"] = vx
            out["wz"] = wz
            # ball lost while turning too long -> search
            if age > 3.0 and el_t > 6.0:
                mem["turn_dir"] = dirn
                goto("search")
        else:
            not_turning()
            out["wz"] = _clamp(_minmag(2.0 * ang, 0.4), -1.2, 1.2) if abs(ang) > 0.06 else 0.0
            out["vx"] = _clamp(0.28 * (1.0 - abs(ang)) * min(1.0, (d - 0.15) / 0.3 + 0.4), 0.12, 0.28)
        return out

    if st == "look":
        not_turning()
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
            not_turning()
            goto("approach")
            return out
        lat = side * bl
        if 0.063 <= bf <= 0.097 and 0.025 <= lat <= 0.06:
            not_turning()
            goto("stop")
            return out
        ef = bf - KICK_F
        el = bl - side * KICK_L
        if bf < 0.045 or (bf < 0.13 and abs(el) > 0.025):
            not_turning()
            out["vx"] = -0.13
            return out
        ang = math.atan2(el, max(ef, 0.04))
        if abs(ang) > 0.35:
            vx, wz = turn(1.0 if ang > 0 else -1.0)
            if vx > 0 and bf < 0.22:
                not_turning()
                out["vx"] = -0.13
                return out
            out["vx"] = vx
            out["wz"] = _clamp(wz, -1.0, 1.0) if TURN_MODES[mem["tmode"]][1] > 1.0 and mem["tmode"] != 0 else wz
        else:
            not_turning()
            out["wz"] = _clamp(_minmag(1.5 * ang, 0.4), -0.9, 0.9) if abs(ang) > 0.1 else 0.0
            out["vx"] = _clamp(0.6 * ef, 0.08, 0.15)
        return out

    if st == "stop":
        not_turning()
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
