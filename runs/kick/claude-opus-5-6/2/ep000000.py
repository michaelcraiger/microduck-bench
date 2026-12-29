import math


def act(obs, mem):
    OFF = 0.042          # desired sideways ball offset at the kick
    t = obs["time_s"]
    x, y, yaw = obs["x_m"], obs["y_m"], obs["yaw_rad"]

    def clamp(v, lo, hi):
        return max(lo, min(hi, v))

    def wrap(a):
        return math.atan2(math.sin(a), math.cos(a))

    if "mode" not in mem:
        mem.update(mode="go", side=0, bv=0.0, bw=0.0, sv=0, sw=0,
                   cv=0.0, cw=0.0, last=None, search_t=None, sdir=1.0,
                   settle_t=0.0, back_t=0.0, back_to=0.2, fails=0,
                   relooks=0, turning=False, kicked=False)

    # measured motion from odometry
    v = w = 0.0
    if mem["last"] is not None:
        lt, lx, ly, lyaw = mem["last"]
        dt = t - lt
        if 0.01 < dt < 1.0:
            v = ((x - lx) * math.cos(yaw) + (y - ly) * math.sin(yaw)) / dt
            w = wrap(yaw - lyaw) / dt
    mem["last"] = (t, x, y, yaw)

    # raise commands that turn out to do nothing
    if abs(mem["cv"]) > 0.01:
        if v * (1 if mem["cv"] > 0 else -1) < 0.02:
            mem["sv"] += 1
            if mem["sv"] >= 4:
                mem["bv"] = min(0.14, mem["bv"] + 0.02)
        else:
            mem["sv"] = 0
            if abs(v) > 0.12:
                mem["bv"] = max(0.0, mem["bv"] - 0.02)
    else:
        mem["sv"] = 0
    if abs(mem["cw"]) > 0.3 and abs(mem["cv"]) < 0.01:
        if w * (1 if mem["cw"] > 0 else -1) < 0.12:
            mem["sw"] += 1
            if mem["sw"] >= 4:
                mem["bw"] = min(0.9, mem["bw"] + 0.1)
        else:
            mem["sw"] = 0
            if abs(w) > 0.8:
                mem["bw"] = max(0.0, mem["bw"] - 0.1)
    else:
        mem["sw"] = 0

    def out(vx, wz, head, kick=None):
        if vx > 0.01:
            vx += mem["bv"]
        elif vx < -0.01:
            vx -= mem["bv"]
        elif wz > 0.01:
            wz += mem["bw"]
        elif wz < -0.01:
            wz -= mem["bw"]
        vx = clamp(vx, -0.3, 0.3)
        wz = clamp(wz, -1.5, 1.5)
        mem["cv"], mem["cw"] = vx, wz
        return {"vx": vx, "wz": wz,
                "head_down": clamp(head, 0.0, 0.6), "kick": kick}

    def start_back(dist):
        mem["mode"] = "back"
        mem["back_t"] = t
        mem["back_to"] = dist
        mem["turning"] = False

    if obs["kicking"]:
        return out(0.0, 0.0, 0.0)

    if mem["kicked"]:
        # still in control after a kick: step back and look again
        mem["kicked"] = False
        mem["fails"] = 0
        mem["side"] = 0
        start_back(0.22)

    f, l = obs["ball_forward_m"], obs["ball_left_m"]
    age = obs["ball_age_s"]
    vis = obs["ball_visible"]
    known = f is not None and l is not None
    if known and age is None:
        age = 0.0
    d = math.hypot(f, l) if known else None

    # ---------- backing up ----------
    if mem["mode"] == "back":
        el = t - mem["back_t"]
        if el > 3.5 or (el > 0.6 and known and d > mem["back_to"]):
            mem["mode"] = "look"
            mem["settle_t"] = t
        else:
            return out(-0.14, 0.0, 0.6)

    # ---------- short stop to get a fresh sighting ----------
    if mem["mode"] == "look":
        el = t - mem["settle_t"]
        if (vis and el > 0.4) or el > 1.4:
            mem["mode"] = "go"
            if not vis and (age is None or age > 2.5):
                mem["mode"] = "search"
                mem["search_t"] = None
        else:
            return out(0.0, 0.0, 0.6 if el < 0.8 else 0.4)

    # ---------- search ----------
    if mem["mode"] == "go":
        if not known:
            mem["mode"] = "search"
            mem["search_t"] = None
        else:
            limit = 3.0 if d > 0.28 else 10.0
            if age > limit:
                mem["mode"] = "search"
                mem["search_t"] = None

    if mem["mode"] == "search":
        if vis and known:
            mem["mode"] = "go"
            mem["side"] = 0
            mem["turning"] = False
        else:
            if mem["search_t"] is None:
                mem["search_t"] = t
                mem["sdir"] = -1.0 if (known and l < 0) else 1.0
            k = int((t - mem["search_t"]) / 8.0) % 3
            return out(0.0, 0.9 * mem["sdir"], (0.35, 0.55, 0.15)[k])

    # ---------- geometry ----------
    if mem["side"] == 0 or d > 0.35:
        if mem["side"] == 0 or abs(l) > 0.06:
            mem["side"] = 1 if l >= 0 else -1
    s = mem["side"]
    bearing = math.atan2(l, f)
    want = s * math.asin(clamp(OFF / max(d, 0.05), 0.0, 0.8))
    err = wrap(bearing - want)

    # ---------- settle, check, kick ----------
    if mem["mode"] == "settle":
        el = t - mem["settle_t"]
        if el < 0.95:
            return out(0.0, 0.0, 0.0)
        sp = obs["ball_speed_mps"]
        if sp is not None and sp > 0.04 and age < 1.0 and el < 3.5:
            return out(0.0, 0.0, 0.0)
        late = t > 48.0
        m = 0.006 if late else 0.0
        ok_f = 0.060 - m <= f <= 0.099 + m
        ok_l = 0.022 - m <= abs(l) <= 0.063 + m
        if age > 8.0 and mem["relooks"] < 2 and not late:
            mem["relooks"] += 1
            start_back(0.22)
            return out(-0.14, 0.0, 0.6)
        if ok_f and ok_l:
            mem["kicked"] = True
            mem["mode"] = "go"
            return out(0.0, 0.0, 0.0, "left" if l > 0 else "right")
        mem["fails"] += 1
        if f < 0.060 or mem["fails"] >= 4:
            mem["fails"] = 0
            start_back(0.20)
            return out(-0.14, 0.0, 0.6)
        mem["mode"] = "go"

    # ---------- approach ----------
    head = clamp(math.atan2(0.18, max(d, 0.05)) + 0.03, 0.15, 0.6)
    if not vis and age > 1.0 and d > 0.28:
        head = clamp(head + (0.15 if int(t / 0.8) % 2 else -0.15), 0.0, 0.6)

    if d < 0.16 and (f < 0.055 or abs(err) > 0.75):
        start_back(0.21)
        return out(-0.14, 0.0, 0.6)

    near = d < 0.27
    enter = 0.20 if near else 0.50
    leave = 0.10 if near else 0.20
    if mem["turning"]:
        if abs(err) < leave:
            mem["turning"] = False
    elif abs(err) > enter:
        mem["turning"] = True

    if mem["turning"]:
        # allow for the turn that continues after the command changes
        e = err - 0.15 * w
        if e * err <= 0:
            return out(0.0, 0.0, head)
        mag = clamp(1.8 * abs(e), 0.45, 1.2)
        return out(0.0, mag if e > 0 else -mag, head)

    if f - 0.25 * max(v, 0.0) <= 0.087:
        mem["mode"] = "settle"
        mem["settle_t"] = t
        return out(0.0, 0.0, 0.0)

    if d > 0.45:
        vx = 0.22
    elif d > 0.27:
        vx = 0.15
    else:
        vx = 0.09
    wz = clamp(2.0 * err, -0.8, 0.8)
    return out(vx, wz, head)
