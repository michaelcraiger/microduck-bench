import math


def act(obs, mem):
    # Changes from version 0:
    #  * It stopped at 0.25 m to look, then could not start walking again with
    #    the head fully down. Now it approaches without that stop, tilts the
    #    head less, and levels it with a stronger command when stalled.
    #  * Small turn commands were ignored, so steering has a minimum size and
    #    turning in place uses the full rate from the start.
    OFF = 0.042
    F_STOP = 0.100
    t = obs["time_s"]
    x, y, yaw = obs["x_m"], obs["y_m"], obs["yaw_rad"]

    def clip(v, lo, hi):
        return max(lo, min(hi, v))

    def wrap(a):
        return math.atan2(math.sin(a), math.cos(a))

    # Motion since the previous decision
    last = mem.get("last")
    mem["last"] = (x, y, yaw)
    still = (last is not None
             and math.hypot(x - last[0], y - last[1]) < 0.005
             and abs(wrap(yaw - last[2])) < 0.03)

    def out(vx=0.0, wz=0.0, head=0.0, kick=None):
        if vx > 0.01:
            kind = "f"
        elif vx < -0.01:
            kind = "b"
        elif abs(wz) > 0.01:
            kind = "t"
        else:
            kind = "s"
        if kind != mem.get("kind"):
            mem["kind"] = kind
            mem["ref"] = (t, x, y, yaw)
            mem["stall"] = 0
        rt, rx, ry, ryaw = mem["ref"]
        if kind != "s" and t - rt >= 1.1:
            moved = math.hypot(x - rx, y - ry)
            turned = abs(wrap(yaw - ryaw))
            if kind == "t":
                ok = turned >= 0.12
            else:
                ok = moved >= 0.018 or turned >= 0.20
            if ok:
                mem["stall"] = 0
            else:
                mem["stall"] = mem.get("stall", 0) + 1
                if kind == "f":
                    mem["hcap"] = 0.35
            mem["ref"] = (t, x, y, yaw)
        s = mem.get("stall", 0)
        if s > 0:
            if kind == "f":
                head = 0.0
                vx = 0.25 if s == 1 else 0.30
                if s >= 2 and s % 2 == 0:
                    # a strong turn is known to start the gait
                    wz = 1.5 if wz >= 0 else -1.5
            elif kind == "b":
                head = 0.0
                vx = -0.30
                if s >= 2 and s % 2 == 0:
                    wz = 1.5
            elif kind == "t":
                wz = 1.5 if wz >= 0 else -1.5
                if s >= 2:
                    head = 0.0
                    vx = 0.05
        return {"vx": clip(vx, -0.3, 0.3), "wz": clip(wz, -1.5, 1.5),
                "head_down": clip(head, 0.0, 0.6), "kick": kick}

    def reset_near():
        mem["settle"] = None
        mem["turn_t"] = None
        mem["back"] = None

    if obs.get("kicking"):
        return out()

    # First call after a kick: do not trust the old ball estimate
    if mem.get("kicked"):
        mem["kicked"] = False
        mem["valid"] = False
        mem["post"] = t
        mem["search_t"] = None
        mem["side"] = None
        reset_near()

    f, l = obs["ball_forward_m"], obs["ball_left_m"]
    age = obs["ball_age_s"]
    have = f is not None and l is not None

    if have and obs["ball_visible"]:
        mem["valid"] = True
        mem["post"] = None
    if have and mem.get("valid"):
        limit = 4.0 if math.hypot(f, l) > 0.32 else 20.0
        if age is not None and age > limit:
            mem["valid"] = False
            reset_near()

    # ---------- search ----------
    if not have or not mem.get("valid"):
        post = mem.get("post")
        if post is not None:
            if t - post < 0.8:
                return out(head=0.45)
            if t - post < 4.0:
                return out(vx=-0.20, head=0.45)
            mem["post"] = None
        if mem.get("search_t") is None:
            mem["search_t"] = t
            mem["sdir"] = -1.0 if (have and l < 0) else 1.0
        phase = int((t - mem["search_t"]) / 10.0) % 3
        return out(wz=1.5 * mem["sdir"], head=(0.30, 0.48, 0.15)[phase])
    mem["search_t"] = None

    d = math.hypot(f, l)
    bearing = math.atan2(l, f)

    # ---------- back away for a new approach ----------
    if mem.get("back") is not None:
        if d > 0.24 or t - mem["back"] > 6.0:
            reset_near()
        else:
            return out(vx=-0.20, head=0.45 if d > 0.17 else 0.0)

    # ---------- choose the foot ----------
    if mem.get("side") is None:
        mem["side"] = 1.0 if l >= 0 else -1.0
    elif d > 0.22 and abs(l) > 0.025 and abs(bearing) < 0.6:
        mem["side"] = 1.0 if l > 0 else -1.0
    side = mem["side"]
    sl = side * l          # sideways position, positive on the chosen side

    err = wrap(bearing - side * math.asin(clip(OFF / max(d, 0.045), 0.0, 1.0)))

    # ---------- standing in front of the ball ----------
    if mem.get("settle") is not None:
        el = t - mem["settle"]
        if el < 1.0:
            return out()
        if 0.060 <= f <= 0.102 and 0.021 <= abs(l) <= 0.064:
            sp = obs.get("ball_speed_mps")
            moving = (sp is not None and sp > 0.05
                      and age is not None and age < 0.5)
            hd = obs.get("head_down")
            level = hd is None or hd < 0.08
            if (level and still and not moving) or el > 3.5:
                mem["kicked"] = True
                mem["settle"] = None
                return out(kick="left" if l > 0 else "right")
            return out()
        mem["settle"] = None
        if d < 0.072 or f < 0.045:
            mem["back"] = t
            return out(vx=-0.20)

    # ---------- turn in place close to the ball ----------
    if mem.get("turn_t") is not None:
        if 0.027 <= sl <= 0.058 and f > 0.045:
            mem["turn_t"] = None
            mem["settle"] = t
            return out()
        if t - mem["turn_t"] > 5.0 or d < 0.068:
            mem["turn_t"] = None
            mem["back"] = t
            return out(vx=-0.20)
        return out(wz=math.copysign(1.5, err))

    if d < 0.16 or f <= F_STOP:
        if d < 0.060 or (f < 0.03 and d < 0.16):
            mem["back"] = t
            return out(vx=-0.20)
        if d < 0.16:
            if f <= F_STOP and 0.021 <= sl <= 0.064:
                mem["settle"] = t
                return out()
            if not 0.021 <= sl <= 0.064:
                mem["turn_t"] = t
                return out(wz=math.copysign(1.5, err))
            # sideways position is good: walk straight on, head level
            return out(vx=0.14)

    # ---------- head tilt while walking ----------
    if d > 0.18:
        head = clip(math.atan2(0.17, d) + 0.06, 0.15, 0.50)
        if age is not None and age > 1.0 and d > 0.30:
            head = 0.50 if int(t / 0.8) % 2 else 0.25
        head = min(head, mem.get("hcap", 0.50))
    else:
        head = 0.0

    # ---------- turn toward the ball ----------
    if mem.get("turning"):
        if abs(err) < 0.28:
            mem["turning"] = False
    elif abs(err) > 0.55:
        mem["turning"] = True
    if mem.get("turning"):
        return out(wz=math.copysign(1.5 if abs(err) > 0.5 else 1.2, err),
                   head=head)

    # ---------- walk, steering with commands the gait does not ignore ------
    if abs(err) > 0.05:
        wz = clip(2.5 * err + math.copysign(0.35, err), -1.2, 1.2)
    else:
        wz = 0.0
    if d > 0.42:
        v = 0.20
    elif d > 0.22:
        v = 0.16
    else:
        v = 0.14
    return out(vx=v, wz=wz, head=head)
