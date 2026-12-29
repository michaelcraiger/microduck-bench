import math

KICK_F = 0.08
KICK_L = 0.042
VX = 0.3
TURN = 1.5
NEAR_OK = 0.15
DONE_D = 0.45


def _clamp(v, a, b):
    return a if v < a else (b if v > b else v)


def _wrap(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


def _sgn(v):
    return 1.0 if v >= 0 else -1.0


def act(obs, mem):
    t = obs["time_s"]
    x = obs["x_m"]
    y = obs["y_m"]
    yaw = obs["yaw_rad"]
    c = math.cos(yaw)
    s = math.sin(yaw)

    if "st" not in mem:
        mem.update({
            "st": "search", "ts": t, "side": None, "wb": None, "wb_t": -99.0,
            "margin": 0.05, "tdir": 1.0, "yacc": 0.0, "lyaw": yaw, "sy0": 0.0,
            "turning": False, "kick_pos": None, "nudges": 0,
            "sx": x, "sy": y, "syaw": yaw, "stop_pending": False,
            "kicks": 0,
        })

    mem["yacc"] += _wrap(yaw - mem["lyaw"])
    mem["lyaw"] = yaw

    out = {"vx": 0.0, "wz": 0.0, "head_down": 0.5, "kick": None}

    def goto(st):
        mem["st"] = st
        mem["ts"] = t
        mem["turning"] = False
        if st == "search":
            mem["sy0"] = mem["yacc"]

    def to_world(f, l):
        return (x + c * f - s * l, y + s * f + c * l)

    def to_rel(wx, wy):
        dx = wx - x
        dy = wy - y
        return (c * dx + s * dy, -s * dx + c * dy)

    if obs.get("kicking"):
        mem["st"] = "post"
        mem["ts"] = t
        out["head_down"] = 0.0
        return out

    bf = obs.get("ball_forward_m")
    bl = obs.get("ball_left_m")
    age = obs.get("ball_age_s")
    vis = bool(obs.get("ball_visible"))
    spd = obs.get("ball_speed_mps")
    have = bf is not None and bl is not None and age is not None
    fresh = have and vis and age < 0.3
    rd = math.hypot(bf, bl) if have else None
    rolling = fresh and spd is not None and spd > 0.15

    st = mem["st"]

    if fresh and st in ("search", "approach", "look", "final", "stop") and NEAR_OK <= rd <= 3.0:
        w = to_world(bf, bl)
        if mem["wb"] is not None and t - mem["wb_t"] < 0.5 and st not in ("final", "stop"):
            ox, oy = mem["wb"]
            w = (0.5 * ox + 0.5 * w[0], 0.5 * oy + 0.5 * w[1])
        mem["wb"] = w
        mem["wb_t"] = t

    def rel():
        if mem["wb"] is not None:
            return to_rel(mem["wb"][0], mem["wb"][1])
        if have:
            return (bf, bl)
        return None

    def goto_loop():
        r = rel()
        mem["tdir"] = -_sgn(math.atan2(r[1], r[0])) if r is not None else 1.0
        mem["side"] = None
        goto("loopturn")

    def in_window(side, f, l):
        lat = side * l
        return 0.060 <= f <= 0.100 and 0.022 <= lat <= 0.063

    el_t = t - mem["ts"]

    # ---------------- done ----------------
    if st == "done":
        out["head_down"] = 0.35
        if fresh and mem["kick_pos"] is not None and el_t > 3.0:
            wx, wy = to_world(bf, bl)
            kx, ky = mem["kick_pos"]
            if math.hypot(wx - kx, wy - ky) < 0.3 and (spd is None or spd < 0.05):
                mem["wb"] = (wx, wy)
                mem["wb_t"] = t
                mem["side"] = None
                mem["nudges"] = 0
                goto("look" if rd >= 0.25 else "loopturn")
        return out

    # ---------------- post kick ----------------
    if st == "post":
        out["head_down"] = 0.35 if int(el_t / 1.0) % 2 == 0 else 0.55
        if el_t < 0.8:
            return out
        if fresh:
            wx, wy = to_world(bf, bl)
            moved = 0.0
            if mem["kick_pos"] is not None:
                kx, ky = mem["kick_pos"]
                moved = math.hypot(wx - kx, wy - ky)
                if moved > DONE_D:
                    goto("done")
                    return out
            if (spd is None or spd < 0.05) and el_t > 1.5:
                mem["wb"] = (wx, wy)
                mem["wb_t"] = t
                mem["side"] = None
                mem["nudges"] = 0
                if rd >= 0.25:
                    goto("look")
                else:
                    goto_loop()
            return out
        if el_t > 3.5:
            mem["nudges"] = 0
            mem["side"] = None
            if mem["kick_pos"] is not None:
                kf, kl = to_rel(mem["kick_pos"][0], mem["kick_pos"][1])
                if math.hypot(kf, kl) < 0.2:
                    # kick probably missed, ball hidden under the beak: back out
                    mem["wb"] = mem["kick_pos"]
                    mem["wb_t"] = t
                    goto_loop()
                    return out
            goto("search")
        return out

    # ---------------- search ----------------
    if st == "search":
        if fresh and 0.12 < rd < 3.0:
            mem["wb"] = to_world(bf, bl)
            mem["wb_t"] = t
            mem["side"] = None
            mem["nudges"] = 0
            goto("approach")
            return out
        if el_t < 0.25:
            r = rel()
            if r is not None:
                mem["tdir"] = _sgn(math.atan2(r[1], r[0]))
        turned = abs(mem["yacc"] - mem["sy0"])
        rev = int(turned / (2 * math.pi + 0.3))
        out["head_down"] = (0.3, 0.5, 0.12)[rev % 3]
        out["wz"] = TURN * mem["tdir"]
        return out

    # ---------------- loop: turn away then walk out ----------------
    if st == "loopturn":
        out["wz"] = TURN * mem["tdir"]
        out["head_down"] = 0.4
        r = rel()
        if r is None or abs(math.atan2(r[1], r[0])) > 1.5 or el_t > 3.5:
            goto("loopwalk")
        return out

    if st == "loopwalk":
        out["vx"] = VX
        out["head_down"] = 0.4
        if el_t > 1.8:
            mem["nudges"] = 0
            goto("approach")
        return out

    r = rel()
    if r is None:
        goto("search")
        out["wz"] = TURN * mem["tdir"]
        return out
    f, l = r
    d = math.hypot(f, l)

    if st in ("approach", "look") and t - mem["wb_t"] > 8.0 and not fresh:
        mem["wb"] = None
        mem["tdir"] = _sgn(math.atan2(l, f))
        goto("search")
        return out

    # ---------------- look ----------------
    if st == "look":
        out["head_down"] = _clamp(math.atan2(0.2, max(d, 0.05)) - 0.05, 0.1, 0.6)
        if (el_t > 1.0 and t - mem["wb_t"] < 0.6) or el_t > 2.0:
            goto("approach")
        return out

    def pick_side():
        if mem["side"] is None:
            mem["side"] = 1.0 if abs(l - KICK_L) <= abs(l + KICK_L) else -1.0
        return mem["side"]

    # ---------------- approach ----------------
    if st == "approach":
        out["head_down"] = _clamp(math.atan2(0.2, max(d, 0.05)) - 0.05, 0.1, 0.6)
        if rolling:
            return out
        if d > 0.5:
            mem["side"] = _sgn(l)
        side = pick_side()
        el = l - side * KICK_L
        if f > 0.05:
            aim = math.atan2(el, max(f, 0.2))
        else:
            aim = math.atan2(l, f)
        if d < 0.24 and not mem["turning"]:
            if f > KICK_F + mem["margin"] + 0.02 and abs(el) < 0.03:
                goto("final")
            else:
                goto_loop()
            return out
        if mem["turning"]:
            if abs(aim) < 0.25:
                mem["turning"] = False
        elif abs(aim) > 0.5:
            mem["turning"] = True
        if mem["turning"]:
            out["wz"] = TURN * _sgn(aim)
            if d < 0.2:
                goto_loop()
            return out
        out["vx"] = VX
        out["wz"] = _clamp(3.0 * aim, -1.0, 1.0)
        if d < 0.30 and f > 0:
            mem["st"] = "final"
            mem["ts"] = t
        return out

    # ---------------- final run (vision-tracked as long as visible) ----------------
    if st == "final":
        out["head_down"] = 0.6
        if fresh and rd > 0.45:
            # ball got pushed away
            mem["side"] = None
            goto("look")
            return out
        side = pick_side()
        el = l - side * KICK_L
        aim = math.atan2(el, max(f, 0.2))
        if f <= KICK_F + mem["margin"] or el_t > 4.0 or abs(aim) > 0.6 or f < 0.03:
            mem["sx"] = x
            mem["sy"] = y
            mem["syaw"] = yaw
            mem["stop_pending"] = True
            goto("stop")
            return out
        out["vx"] = VX
        out["wz"] = _clamp(3.0 * aim, -0.8, 0.8)
        return out

    # ---------------- stop, settle, verify with head down ----------------
    if st == "stop":
        out["head_down"] = 0.6
        if el_t < 1.2:
            return out
        if mem["stop_pending"]:
            mem["stop_pending"] = False
            dx = x - mem["sx"]
            dy = y - mem["sy"]
            travel = math.cos(mem["syaw"]) * dx + math.sin(mem["syaw"]) * dy
            if -0.01 < travel < 0.15:
                mem["margin"] = _clamp(0.5 * mem["margin"] + 0.5 * travel, 0.03, 0.12)
        if fresh and rd > 0.4:
            mem["side"] = None
            goto("look")
            return out
        side = pick_side()
        ks = None
        if in_window(side, f, l):
            ks = side
        elif in_window(-side, f, l):
            ks = -side
        if ks is not None:
            mem["side"] = ks
            goto("aim")
            return out
        lat_err = min(abs(l - KICK_L), abs(l + KICK_L))
        if 0.11 < f < 0.26 and lat_err < 0.025 and mem["nudges"] < 2:
            mem["nudges"] += 1
            mem["side"] = 1.0 if abs(l - KICK_L) <= abs(l + KICK_L) else -1.0
            goto("final")
            return out
        if d > 0.3:
            mem["side"] = None
            goto("approach")
        else:
            goto_loop()
        return out

    # ---------------- aim: level head, verify ball not visible far away, kick ----------------
    if st == "aim":
        out["head_down"] = 0.0
        if el_t > 0.4 and fresh and rd > 0.2:
            mem["wb"] = to_world(bf, bl)
            mem["wb_t"] = t
            mem["side"] = None
            mem["nudges"] = 0
            goto("look")
            return out
        if el_t < 1.0:
            return out
        side = mem["side"] if mem["side"] is not None else _sgn(l)
        still = spd is None or spd < 0.05 or (age is not None and age > 1.0)
        if still:
            mem["kick_pos"] = to_world(f, l)
            mem["kicks"] += 1
            out["kick"] = "left" if side > 0 else "right"
            goto("post")
            return out
        if el_t > 3.0:
            goto("stop")
        return out

    goto("search")
    return out
