import math

KICK_F = 0.08
KICK_L = 0.042
TURN_W = 1.5


def _clamp(v, a, b):
    return a if v < a else (b if v > b else v)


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


def act(obs, mem):
    t = obs["time_s"]
    yaw = obs["yaw_rad"]
    if "state" not in mem:
        mem.update({
            "state": "search", "ts": t, "side": None, "kick_pos": None,
            "turn_dir": 1.0, "margin": 0.04, "vx_walk": 0.22, "turn_gain": 0.08,
            "learn": None, "ticks": 0, "nticks": 0, "pdir": 1.0,
            "last_yaw": yaw, "yaw_acc": 0.0, "search_y0": 0.0,
            "post_backed": False, "back_next": "settle",
            "walk_start_bf": None, "walk_stop_bf": None,
        })

    mem["yaw_acc"] += _wrap(yaw - mem["last_yaw"])
    mem["last_yaw"] = yaw

    out = {"vx": 0.0, "wz": 0.0, "head_down": 0.5, "kick": None}

    if obs.get("kicking"):
        mem["state"] = "post"
        mem["ts"] = t
        mem["post_backed"] = False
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
        mem["ticks"] = 0
        if st == "search":
            mem["search_y0"] = mem["yaw_acc"]

    def in_window(side):
        lat = side * bl
        return 0.062 <= bf <= 0.100 and 0.022 <= lat <= 0.063

    st = mem["state"]
    el_t = t - mem["ts"]

    if st == "done":
        out["head_down"] = 0.4
        return out

    # ---------------- after a kick ----------------
    if st == "post":
        out["head_down"] = 0.4 if int(el_t / 1.0) % 2 == 0 else 0.6
        if el_t < 1.0:
            return out
        if fresh and vis:
            if mem["kick_pos"] is not None:
                wx, wy = _world(obs, bf, bl)
                kx, ky = mem["kick_pos"]
                if math.hypot(wx - kx, wy - ky) > 0.32:
                    goto("done")
                    return out
            if spd is None or spd < 0.05:
                mem["side"] = None
                goto("approach")
            return out
        if el_t > 2.5:
            if not mem["post_backed"]:
                mem["post_backed"] = True
                mem["back_next"] = "post"
                goto("back")
            else:
                goto("search")
        return out

    # ---------------- search ----------------
    if st == "search":
        if vis and fresh:
            goto("approach")
            return out
        if el_t < 0.25 and have:
            mem["turn_dir"] = 1.0 if math.atan2(bl, bf) >= 0 else -1.0
        turned = abs(mem["yaw_acc"] - mem["search_y0"])
        rev = int(turned / (2 * math.pi + 0.3))
        out["head_down"] = (0.3, 0.5, 0.15)[rev % 3]
        out["wz"] = TURN_W * mem["turn_dir"]
        return out

    # ---------------- back off ----------------
    if st == "back":
        out["vx"] = -0.28
        out["head_down"] = 0.6
        mem["ticks"] += 1
        if mem["ticks"] >= 5:
            nxt = mem["back_next"]
            mem["back_next"] = "settle"
            mem["learn"] = None
            goto(nxt)
        return out

    if not have or (age > 12.0 and not vis):
        goto("search")
        return out

    # ---------------- approach ----------------
    if st == "approach":
        out["head_down"] = _clamp(math.atan2(0.2, max(d, 0.05)) - 0.05, 0.1, 0.6)
        if spd is not None and spd > 0.15:
            return out
        side = mem["side"]
        if side is None:
            side = 1.0 if bl >= 0 else -1.0
        if d < 0.5:
            mem["side"] = side
        ball_ang = math.atan2(bl, bf)
        ang = math.atan2(bl - side * KICK_L, bf)
        if d < 0.30:
            if abs(ball_ang) < 0.5:
                mem["learn"] = None
                goto("settle")
            elif d < 0.15:
                mem["back_next"] = "approach"
                goto("back")
            else:
                out["wz"] = TURN_W if ball_ang > 0 else -TURN_W
            return out
        if abs(ang) > 0.35:
            out["wz"] = TURN_W if ang > 0 else -TURN_W
        else:
            out["vx"] = 0.25
            out["wz"] = _clamp(3.0 * ang, -1.2, 1.2)
        return out

    # ---------------- settle & decide ----------------
    if st == "settle":
        out["head_down"] = 0.6
        if el_t < 1.0:
            return out
        lr = mem["learn"]
        mem["learn"] = None
        if lr is not None:
            if lr[0] == "turn":
                dy = abs(_wrap(yaw - lr[1]))
                g = dy / max(1, lr[2])
                mem["turn_gain"] = _clamp(0.5 * mem["turn_gain"] + 0.5 * g, 0.03, 0.3)
            elif lr[0] == "walk":
                b_start, b_stop = lr[1], lr[2]
                if b_start - bf < 0.01:
                    mem["vx_walk"] = min(0.3, mem["vx_walk"] + 0.03)
                else:
                    over = b_stop - bf
                    mem["margin"] = _clamp(0.5 * mem["margin"] + 0.5 * over, 0.0, 0.1)
        if spd is not None and spd > 0.1:
            return out
        if d > 0.36:
            goto("approach")
            return out
        if bf < 0.18:
            side = 1.0 if abs(bl - KICK_L) <= abs(bl + KICK_L) else -1.0
        else:
            side = mem["side"] if mem["side"] is not None else (1.0 if bl >= 0 else -1.0)
        mem["side"] = side
        el = bl - side * KICK_L
        if in_window(side):
            goto("prep")
            return out
        if bf < 0.055 or (bf < 0.15 and abs(el) > 0.02):
            mem["back_next"] = "settle"
            goto("back")
            return out
        if abs(el) > 0.02:
            a = math.atan2(el, max(bf, 0.05))
            n = int(round(abs(a) / mem["turn_gain"]))
            if n == 0 and abs(el) > 0.03:
                n = 1
            n = min(n, 6)
            if n > 0:
                mem["nticks"] = n
                mem["pdir"] = 1.0 if a > 0 else -1.0
                mem["learn"] = ("turn", yaw, n)
                goto("tpulse")
                return out
        if bf > 0.10:
            mem["walk_start_bf"] = bf
            goto("walk")
            return out
        mem["back_next"] = "settle"
        goto("back")
        return out

    # ---------------- turn pulse ----------------
    if st == "tpulse":
        out["head_down"] = 0.6
        if mem["ticks"] < mem["nticks"]:
            mem["ticks"] += 1
            out["wz"] = TURN_W * mem["pdir"]
            return out
        goto("settle")
        return out

    # ---------------- walk in ----------------
    if st == "walk":
        out["head_down"] = 0.6
        mem["ticks"] += 1
        if (bf <= KICK_F + mem["margin"] and mem["ticks"] > 2) or mem["ticks"] > 15:
            mem["learn"] = ("walk", mem["walk_start_bf"], bf)
            goto("settle")
            return out
        out["vx"] = mem["vx_walk"]
        return out

    # ---------------- prepare kick ----------------
    if st == "prep":
        out["head_down"] = 0.0
        if el_t < 1.0:
            return out
        side = mem["side"] if mem["side"] is not None else (1.0 if bl >= 0 else -1.0)
        still = spd is None or spd < 0.03
        if in_window(side) and still:
            mem["kick_pos"] = _world(obs, bf, bl)
            out["kick"] = "left" if side > 0 else "right"
            goto("post")
            mem["post_backed"] = False
            return out
        goto("settle")
        return out

    goto("search")
    return out
