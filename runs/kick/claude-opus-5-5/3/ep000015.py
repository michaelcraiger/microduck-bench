import math

KICK_F = 0.08
KICK_L = 0.042
VX = 0.3
TURN = 1.5
STAGE_D = 0.32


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
            "st": "search", "ts": t, "ticks": 0, "side": None,
            "wb": None, "wb_t": -99.0, "odd": 0, "cand": None,
            "margin": 0.05, "amargin": 0.04, "tg": 0.12,
            "tdir": 1.0, "yacc": 0.0, "sy0": 0.0, "turning": False,
            "kick_pos": None, "nudges": 0, "tries": 0, "minticks": 0,
            "px": x, "py": y, "pyaw": yaw, "still": 0,
            "acc": [0.0, 0.0, 0], "plearn": None, "cpend": None,
            "stop_f": None, "pn": 0, "pdir": 1.0,
        })

    dm = math.hypot(x - mem["px"], y - mem["py"])
    dyw = _wrap(yaw - mem["pyaw"])
    mem["still"] = mem["still"] + 1 if (dm < 0.004 and abs(dyw) < 0.02) else 0
    mem["yacc"] += dyw
    mem["px"] = x
    mem["py"] = y
    mem["pyaw"] = yaw

    out = {"vx": 0.0, "wz": 0.0, "head_down": 0.4, "kick": None}

    if obs.get("kicking"):
        mem["st"] = "post"
        mem["ts"] = t
        mem["ticks"] = 0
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

    def goto(st):
        mem["st"] = st
        mem["ts"] = t
        mem["ticks"] = 0
        mem["turning"] = False
        if st == "search":
            mem["sy0"] = mem["yacc"]
            mem["cand"] = None

    def to_world(f, l):
        return (x + c * f - s * l, y + s * f + c * l)

    def to_rel(wx, wy):
        dx = wx - x
        dy = wy - y
        return (c * dx + s * dy, -s * dx + c * dy)

    def rel():
        if mem["wb"] is not None:
            return to_rel(mem["wb"][0], mem["wb"][1])
        if have:
            return (bf, bl)
        return None

    def upd_wb():
        if not fresh or rd < 0.25 or rd > 2.0:
            return
        w = to_world(bf, bl)
        jump = False
        old = mem["wb"]
        if old is not None and t - mem["wb_t"] < 3.0:
            if math.hypot(w[0] - old[0], w[1] - old[1]) > 0.3:
                mem["odd"] += 1
                if mem["odd"] < 3:
                    return
                jump = True
        mem["odd"] = 0
        if not jump and old is not None and t - mem["wb_t"] < 0.6:
            w = (0.5 * (w[0] + old[0]), 0.5 * (w[1] + old[1]))
        mem["wb"] = w
        mem["wb_t"] = t

    def goto_loop():
        r = rel()
        mem["tdir"] = -_sgn(math.atan2(r[1], r[0])) if r is not None else 1.0
        mem["side"] = None
        goto("loopturn")

    def in_window(side, f, l):
        lat = side * l
        return 0.056 <= f <= 0.104 and 0.018 <= lat <= 0.067

    def head_for(d, lo=0.1):
        return _clamp(math.atan2(0.2, max(d, 0.05)) - 0.05, lo, 0.6)

    st = mem["st"]
    el_t = t - mem["ts"]

    if st in ("approach", "loopturn", "loopwalk"):
        upd_wb()

    # ---------------- post kick ----------------
    if st == "post":
        out["head_down"] = (0.15, 0.4, 0.6)[int(el_t / 0.8) % 3]
        if el_t < 0.6:
            return out
        if fresh and rd < 2.0:
            w = to_world(bf, bl)
            if (spd is None or spd < 0.05) and el_t > 1.5:
                mem["wb"] = w
                mem["wb_t"] = t
                mem["odd"] = 0
                mem["side"] = None
                mem["nudges"] = 0
                mem["tries"] = 0
                if rd >= 0.3:
                    goto("approach")
                else:
                    goto_loop()
            return out
        if el_t > 4.0:
            mem["side"] = None
            mem["tries"] = 0
            if mem["kick_pos"] is not None:
                kf, kl = to_rel(mem["kick_pos"][0], mem["kick_pos"][1])
                if math.hypot(kf, kl) < 0.2:
                    mem["wb"] = mem["kick_pos"]
                    mem["wb_t"] = t
                    goto_loop()
                    return out
            goto("search")
        return out

    # ---------------- search ----------------
    if st == "search":
        if el_t < 0.25:
            r = rel()
            if r is not None:
                mem["tdir"] = _sgn(math.atan2(r[1], r[0]))
        turned = abs(mem["yacc"] - mem["sy0"])
        rev = int(turned / (2 * math.pi + 0.3))
        out["head_down"] = (0.3, 0.5, 0.12)[rev % 3]
        out["wz"] = TURN * mem["tdir"]
        if fresh and 0.12 < rd < 2.0:
            w = to_world(bf, bl)
            cd = mem["cand"]
            ok = rd < 0.7
            if cd is not None and t - cd[2] < 0.5 and math.hypot(w[0] - cd[0], w[1] - cd[1]) < 0.3:
                ok = True
                w = (0.5 * (w[0] + cd[0]), 0.5 * (w[1] + cd[1]))
            if ok:
                mem["wb"] = w
                mem["wb_t"] = t
                mem["odd"] = 0
                mem["side"] = None
                mem["nudges"] = 0
                mem["tries"] = 0
                goto("approach")
                out["wz"] = 0.0
                return out
            mem["cand"] = (w[0], w[1], t)
            out["wz"] = 0.0
        return out

    # ---------------- loop: turn away, walk out ----------------
    if st == "loopturn":
        out["wz"] = TURN * mem["tdir"]
        out["head_down"] = 0.4
        r = rel()
        if r is None or abs(math.atan2(r[1], r[0])) > 1.4 or el_t > 3.5:
            goto("loopwalk")
        return out

    if st == "loopwalk":
        out["vx"] = VX
        out["head_down"] = 0.4
        if el_t > 1.8:
            mem["nudges"] = 0
            mem["tries"] = 0
            goto("approach")
        return out

    r = rel()
    if r is None:
        goto("search")
        out["wz"] = TURN * mem["tdir"]
        return out
    f, l = r
    d = math.hypot(f, l)

    if st in ("approach", "stage", "tpulse") and t - mem["wb_t"] > 8.0 and not fresh:
        mem["wb"] = None
        mem["tdir"] = _sgn(math.atan2(l, f))
        goto("search")
        return out

    # ---------------- approach (walk to staging distance) ----------------
    if st == "approach":
        out["head_down"] = head_for(d)
        if rolling:
            return out
        if mem["side"] is None or d > 0.5:
            mem["side"] = _sgn(l)
        side = mem["side"]
        el = l - side * KICK_L
        if f > 0.05:
            aim = math.atan2(el, max(f, 0.2))
        else:
            aim = math.atan2(l, f)
        if d <= STAGE_D + mem["amargin"]:
            mem["cpend"] = d if not mem["turning"] else None
            mem["plearn"] = None
            mem["tries"] = 0
            goto("stage")
            return out
        if mem["turning"]:
            if abs(aim) < 0.25:
                mem["turning"] = False
        elif abs(aim) > 0.5:
            mem["turning"] = True
        if mem["turning"]:
            out["wz"] = TURN * _sgn(aim)
            return out
        out["vx"] = VX
        out["wz"] = _clamp(3.0 * aim, -1.0, 1.0)
        return out

    # ---------------- stage: stand, measure precisely, align heading ----------------
    if st == "stage":
        if mem["ticks"] == 0:
            mem["acc"] = [0.0, 0.0, 0]
        mem["ticks"] += 1
        acc = mem["acc"]
        out["head_down"] = head_for(d, 0.3)
        if el_t > 2.0 and acc[2] == 0:
            out["head_down"] = 0.6 if int(el_t / 0.8) % 2 == 0 else 0.35
        if el_t < 0.8:
            return out
        if fresh and 0.15 <= rd <= 1.2:
            w = to_world(bf, bl)
            acc[0] += w[0]
            acc[1] += w[1]
            acc[2] += 1
        n = acc[2]
        if n < 3 and el_t < 2.0:
            return out
        if n == 0 and el_t < 3.6:
            return out
        # learn turn gain from last pulse
        pl = mem["plearn"]
        if pl is not None:
            mem["plearn"] = None
            g = pl[2] * _wrap(yaw - pl[0]) / max(1, pl[1])
            mem["tg"] = _clamp(0.5 * mem["tg"] + 0.5 * max(g, 0.02), 0.03, 0.35)
        if n > 0:
            mem["wb"] = (acc[0] / n, acc[1] / n)
            mem["wb_t"] = t
            mem["odd"] = 0
        elif t - mem["wb_t"] > 4.0:
            goto_loop()
            return out
        f, l = rel()
        d = math.hypot(f, l)
        if mem["cpend"] is not None:
            over = mem["cpend"] - d
            if -0.05 < over < 0.2:
                mem["amargin"] = _clamp(0.5 * mem["amargin"] + 0.5 * over, 0.0, 0.12)
            mem["cpend"] = None
        if d > 0.48:
            mem["side"] = None
            goto("approach")
            return out
        if d < 0.2:
            goto_loop()
            return out
        phi = math.atan2(l, f)

        def need(sd):
            return _wrap(phi - math.asin(_clamp(sd * KICK_L / d, -0.9, 0.9)))

        s0 = mem["side"]
        if s0 is None:
            side = 1.0 if abs(need(1.0)) <= abs(need(-1.0)) else -1.0
        else:
            side = s0
            if abs(need(-s0)) + 0.1 < abs(need(s0)):
                side = -s0
        mem["side"] = side
        a = need(side)
        tol = 0.06 if mem["tries"] < 3 else 0.12
        if abs(a) > tol and mem["tries"] < 6:
            nt = int(round(abs(a) / mem["tg"]))
            nt = int(_clamp(nt, 1, 8))
            mem["pn"] = nt
            mem["pdir"] = _sgn(a)
            mem["tries"] += 1
            mem["plearn"] = (yaw, nt, _sgn(a))
            goto("tpulse")
            return out
        if abs(a) > 0.25:
            goto_loop()
            return out
        mem["nudges"] = 0
        mem["minticks"] = 0
        mem["stop_f"] = None
        goto("final")
        out["head_down"] = 0.0
        return out

    # ---------------- turn pulse ----------------
    if st == "tpulse":
        out["head_down"] = head_for(d, 0.3)
        if mem["ticks"] < mem["pn"]:
            mem["ticks"] += 1
            out["wz"] = TURN * mem["pdir"]
            return out
        mem["cpend"] = None
        goto("stage")
        return out

    # ---------------- final blind run on odometry ----------------
    if st == "final":
        out["head_down"] = 0.0
        side = mem["side"] if mem["side"] is not None else _sgn(l)
        mem["side"] = side
        el = l - side * KICK_L
        aim = math.atan2(el, max(f - 0.04, 0.12))
        mem["ticks"] += 1
        if mem["ticks"] > mem["minticks"] and (
                f <= KICK_F + mem["margin"] or el_t > 6.0 or abs(aim) > 0.6 or f < 0.03):
            mem["stop_f"] = f
            goto("stop")
            return out
        out["vx"] = VX
        out["wz"] = _clamp(2.0 * aim, -0.6, 0.6) if abs(aim) > 0.05 else 0.0
        return out

    # ---------------- stop and settle ----------------
    if st == "stop":
        out["head_down"] = 0.0
        if el_t < 1.0 or (mem["still"] < 2 and el_t < 2.5):
            return out
        if mem["stop_f"] is not None:
            over = mem["stop_f"] - f
            if -0.02 < over < 0.2:
                mem["margin"] = _clamp(0.5 * mem["margin"] + 0.5 * over, 0.0, 0.14)
            mem["stop_f"] = None
        side = mem["side"] if mem["side"] is not None else _sgn(l)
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
        if 0.115 < f < 0.24 and lat_err < 0.022 and mem["nudges"] < 2:
            mem["nudges"] += 1
            mem["side"] = 1.0 if abs(l - KICK_L) <= abs(l + KICK_L) else -1.0
            mem["minticks"] = 1
            goto("final")
            return out
        if d > 0.3:
            mem["side"] = None
            goto("approach")
        else:
            goto_loop()
        return out

    # ---------------- aim: level head, sanity check, kick ----------------
    if st == "aim":
        out["head_down"] = 0.0
        if el_t > 0.4 and fresh and rd > 0.25:
            mem["wb"] = to_world(bf, bl)
            mem["wb_t"] = t
            mem["odd"] = 0
            mem["side"] = None
            mem["tries"] = 0
            mem["cpend"] = None
            goto("approach" if rd > 0.45 else "stage")
            return out
        if el_t < 0.6 or (mem["still"] < 2 and el_t < 2.0):
            return out
        side = mem["side"] if mem["side"] is not None else _sgn(l)
        mem["kick_pos"] = to_world(f, l)
        out["kick"] = "left" if side > 0 else "right"
        goto("post")
        return out

    goto("search")
    return out
