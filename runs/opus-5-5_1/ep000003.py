import math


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


LAT_T = 0.042
F_LO, F_HI = 0.058, 0.102


def _head_for(dist):
    return _clamp(math.atan2(0.18, max(dist, 0.05)) - 0.08, 0.05, 0.6)


def _out(mem, vx=0.0, wz=0.0, head=0.3, kick=None, typ=None):
    mem["last_type"] = typ
    return {"vx": _clamp(vx, -0.3, 0.3), "wz": _clamp(wz, -1.5, 1.5),
            "head_down": _clamp(head, 0.0, 0.6), "kick": kick}


def _turn(mem, d, head, back=False):
    wz = d * mem["wmag"]
    if mem["turn_vx"]:
        vx = -mem["vmin"] if back else 0.8 * mem["vmin"]
        return _out(mem, vx, wz, head, typ="turnwalk")
    return _out(mem, 0.0, wz, head, typ="turn")


def _walk(mem, vx, wz, head):
    typ = "fwd" if abs(wz) < 0.3 else "walkturn"
    return _out(mem, vx, wz, head, typ=typ)


def _escalate(mem):
    h = mem["hist"]
    if len(h) < 11:
        return
    last = h[-11:]
    types = [e[4] for e in last[1:]]
    if all(tp == "turn" for tp in types):
        dyaw = 0.0
        for a, b in zip(last[:-1], last[1:]):
            dyaw += _wrap(b[3] - a[3])
        if abs(dyaw) < 0.35:
            if mem["wmag"] < 1.5:
                mem["wmag"] = 1.5
            else:
                mem["turn_vx"] = True
            mem["hist"] = h[-1:]
            return
    if all(tp == "fwd" for tp in types):
        dd = math.hypot(last[-1][1] - last[0][1], last[-1][2] - last[0][2])
        if dd < 0.04 and mem["vmin"] < 0.3:
            mem["vmin"] = min(0.3, mem["vmin"] + 0.04)
            mem["hist"] = h[-1:]


def act(obs, mem):
    t = obs.get("time_s", 0.0) or 0.0
    if "state" not in mem:
        mem.update(state="SEARCH", t0=t, side=None, tick=0, search_dir=1.0,
                   post_t=None, kicks=0, hist=[], last_type=None,
                   vmin=0.14, wmag=1.2, turn_vx=False, f_stop=0.115,
                   backing=False, align_t=None, settle_n=0)
    mem["tick"] += 1
    x = obs.get("x_m") or 0.0
    y = obs.get("y_m") or 0.0
    yaw = obs.get("yaw_rad") or 0.0
    mem["hist"].append((t, x, y, yaw, mem["last_type"]))
    if len(mem["hist"]) > 14:
        mem["hist"] = mem["hist"][-14:]
    _escalate(mem)

    vis = bool(obs.get("ball_visible"))
    f = obs.get("ball_forward_m")
    l = obs.get("ball_left_m")
    age = obs.get("ball_age_s")
    spd = obs.get("ball_speed_mps") or 0.0
    known = f is not None and l is not None
    dist = math.hypot(f, l) if known else None
    elapsed = t - mem["t0"]

    # ---------------- kick in progress ----------------
    if obs.get("kicking"):
        mem["state"] = "KICKING"
        mem["hist"] = []
        return _out(mem, 0, 0, 0.0)
    if mem["state"] == "KICKING":
        mem["state"] = "POST"
        mem["post_t"] = t

    st = mem["state"]
    if st == "DONE":
        return _out(mem, 0, 0, 0.3)

    # ---------------- after kick ----------------
    if st == "POST":
        el = t - mem["post_t"]
        if el < 1.0:
            return _out(mem, 0, 0, 0.45)
        if known and vis:
            if dist > 0.30 or spd > 0.12:
                mem["state"] = "DONE"
                return _out(mem, 0, 0, 0.3)
            if spd < 0.05:
                mem["state"] = "APPROACH"
                mem["backing"] = False
                st = "APPROACH"
        if st == "POST":
            if el < 2.8:
                return _walk(mem, -mem["vmin"], 0, 0.6)
            mem["state"] = "SEARCH"
            st = "SEARCH"

    # ---------------- freshness ----------------
    fresh = known and age is not None and (
        age < 2.5 or (dist < 0.35 and age < 15.0))

    if st != "SEARCH" and not fresh:
        if known:
            mem["search_dir"] = _sgn(l)
        mem["state"] = "SEARCH"
        st = "SEARCH"

    # ---------------- search ----------------
    if st == "SEARCH":
        if vis and known:
            mem["state"] = "APPROACH"
            st = "APPROACH"
        else:
            if known:
                mem["search_dir"] = _sgn(l)
            head = 0.25 if (mem["tick"] // 8) % 2 == 0 else 0.45
            return _turn(mem, mem["search_dir"], head)

    # ---------------- foot choice ----------------
    if mem["side"] is None or dist > 0.5:
        mem["side"] = _sgn(l)
    side = mem["side"]
    lat_t = side * LAT_T
    err_l = l - lat_t

    loos = _clamp((elapsed - 35.0) / 15.0, 0.0, 1.0)
    l_tol = 0.016 + 0.008 * loos
    vmin = mem["vmin"]

    # ---------------- approach ----------------
    if st == "APPROACH":
        if dist <= 0.30:
            mem["state"] = "ALIGN"
            mem["align_t"] = mem["align_t"] or t
            mem["backing"] = False
            st = "ALIGN"
        else:
            b = math.atan2(l - lat_t * min(1.0, 0.3 / dist), f)
            head = _head_for(dist)
            if abs(b) > 0.5:
                return _turn(mem, _sgn(b), head)
            wz = _clamp(2.0 * b, -1.2, 1.2)
            if abs(b) > 0.1 and abs(wz) < 0.4:
                wz = 0.4 * _sgn(b)
            if abs(b) < 0.06:
                wz = 0.0
            vx = _clamp(0.12 + 0.6 * (dist - 0.30), vmin, 0.25)
            if spd > 0.15:
                vx = vmin
            return _walk(mem, vx, wz, head)

    # ---------------- alignment ----------------
    if st == "ALIGN":
        if dist > 0.42:
            mem["state"] = "APPROACH"
            mem["backing"] = False
            return _out(mem, 0, 0, _head_for(dist))
        head = _head_for(dist)
        ang = math.atan2(err_l, max(f, 0.08))

        if f < 0.05 or (f < 0.14 and abs(err_l) > 0.028):
            mem["backing"] = True
        if mem["backing"]:
            if f > 0.22:
                mem["backing"] = False
            else:
                wz = 0.6 * _sgn(err_l) if abs(err_l) > l_tol else 0.0
                return _walk(mem, -vmin, wz, 0.6)

        if abs(err_l) > l_tol and f >= 0.14:
            if f > 0.19 and abs(ang) < 0.35:
                wz = _sgn(ang) * _clamp(2.0 * abs(ang), 0.5, 1.0)
                return _walk(mem, vmin, wz, head)
            return _turn(mem, _sgn(err_l), head, back=True)

        if f > mem["f_stop"]:
            wz = _clamp(1.5 * ang, -0.4, 0.4)
            if abs(wz) < 0.15:
                wz = 0.0
            return _walk(mem, vmin, wz, head)

        if f >= F_LO - 0.005:
            mem["state"] = "SETTLE"
            mem["settle_n"] = 0
            return _out(mem, 0, 0, 0.6)

        mem["backing"] = True
        return _walk(mem, -vmin, 0, 0.6)

    # ---------------- settle and kick ----------------
    if st == "SETTLE":
        mem["settle_n"] += 1
        n = mem["settle_n"]
        if spd > 0.06:
            mem["settle_n"] = 0
            return _out(mem, 0, 0, 0.6)
        if n <= 5:
            return _out(mem, 0, 0, 0.6)
        if n == 6:
            # learn stopping overshoot
            if f < F_LO:
                mem["f_stop"] = min(0.16, mem["f_stop"] + 0.01)
            elif f > F_HI:
                mem["f_stop"] = max(0.09, mem["f_stop"] - 0.01)
            ok_f = (F_LO - 0.004 * loos) <= f <= (F_HI + 0.006 * loos)
            ok_l = abs(err_l) <= l_tol + 0.005
            if not (ok_f and ok_l):
                mem["state"] = "ALIGN"
                if f < F_LO or abs(err_l) > 0.022:
                    mem["backing"] = True
                return _out(mem, 0, 0, 0.6)
        if n < 10:
            return _out(mem, 0, 0, 0.0)
        mem["state"] = "KICKING"
        mem["kicks"] += 1
        return _out(mem, 0, 0, 0.0, "left" if side > 0 else "right")

    mem["state"] = "SEARCH"
    return _turn(mem, mem["search_dir"], 0.3)
