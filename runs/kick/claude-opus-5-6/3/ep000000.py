import math


def act(obs, mem):
    OFF = 0.042          # desired sideways offset of the ball at the kick
    D_MIN, D_MAX = 0.076, 0.105
    t = obs["time_s"]

    def clip(v, lo, hi):
        return max(lo, min(hi, v))

    def out(vx=0.0, wz=0.0, head=0.0, kick=None):
        # Boost commands when odometry shows that the gait ignores them
        x, y, yaw = obs["x_m"], obs["y_m"], obs["yaw_rad"]
        if abs(vx) > 0.01:
            kind = "f" if vx > 0 else "b"
        elif abs(wz) > 0.01:
            kind = "t"
        else:
            kind = "s"
        if kind != mem.get("kind"):
            mem["kind"] = kind
            mem["ref"] = (t, x, y, yaw)
        rt, rx, ry, ryaw = mem["ref"]
        if t - rt >= 1.2:
            moved = math.hypot(x - rx, y - ry)
            dyaw = yaw - ryaw
            turned = abs(math.atan2(math.sin(dyaw), math.cos(dyaw)))
            if kind in ("f", "b") and moved < 0.02:
                mem["bv"] = min(0.15, mem.get("bv", 0.0) + 0.03)
            if kind == "t" and turned < 0.10:
                mem["bw"] = min(0.9, mem.get("bw", 0.0) + 0.25)
            mem["ref"] = (t, x, y, yaw)
        if kind in ("f", "b"):
            vx += math.copysign(mem.get("bv", 0.0), vx)
        elif kind == "t":
            bw = mem.get("bw", 0.0)
            wz += math.copysign(bw, wz)
            if bw >= 0.85:
                vx = 0.04
        return {"vx": clip(vx, -0.3, 0.3), "wz": clip(wz, -1.5, 1.5),
                "head_down": clip(head, 0.0, 0.6), "kick": kick}

    if obs.get("kicking"):
        return out()

    # First call after a kick: the old ball estimate is no longer trusted
    if mem.get("kicked"):
        mem["kicked"] = False
        mem["valid"] = False
        mem["post"] = t
        mem["n"] = 0
        mem["back"] = None
        mem["looked"] = False
        mem["look_t"] = None
        mem["search_t"] = None

    f, l = obs["ball_forward_m"], obs["ball_left_m"]
    age = obs["ball_age_s"]
    have = f is not None and l is not None

    if have and obs["ball_visible"]:
        mem["valid"] = True
        mem["post"] = None
    if have and mem.get("valid"):
        limit = 5.0 if math.hypot(f, l) > 0.30 else 15.0
        if age is not None and age > limit:
            mem["valid"] = False
            mem["n"] = 0
            mem["back"] = None
            mem["looked"] = False
            mem["look_t"] = None

    # ---------- search ----------
    if not have or not mem.get("valid"):
        post = mem.get("post")
        if post is not None:
            if t - post < 0.8:
                return out(head=0.35)
            if t - post < 2.8:
                return out(vx=-0.15, head=0.5)
            mem["post"] = None
        if mem.get("search_t") is None:
            mem["search_t"] = t
            mem["sdir"] = -1.0 if (have and l < 0) else 1.0
        phase = int((t - mem["search_t"]) / 8.0) % 3
        return out(wz=1.0 * mem["sdir"], head=(0.3, 0.5, 0.12)[phase])

    mem["search_t"] = None
    d = math.hypot(f, l)
    bearing = math.atan2(l, f)

    # ---------- back away from the ball for a new approach ----------
    if mem.get("back") is not None:
        if f > 0.20 or t - mem["back"] > 4.0:
            mem["back"] = None
            mem["looked"] = False
            mem["look_t"] = None
        else:
            return out(vx=-0.14, head=0.6)

    # ---------- kick if the ball is in the zone ----------
    if 0.063 <= f <= 0.098 and 0.024 <= abs(l) <= 0.061:
        mem["n"] = mem.get("n", 0) + 1
        sp = obs.get("ball_speed_mps")
        moving = (sp is not None and sp > 0.05
                  and age is not None and age < 0.5)
        hd = obs.get("head_down")
        level = hd is None or hd < 0.08
        n = mem["n"]
        if (n >= 6 and level and not moving) or n >= 16:
            mem["kicked"] = True
            mem["n"] = 0
            return out(kick="left" if l > 0 else "right")
        return out()

    # Just left the zone while settling: let the robot come to rest first
    if 0 < mem.get("n", 0) < 4:
        mem["n"] += 1
        return out()
    mem["n"] = 0

    # ---------- choose the foot while still far away ----------
    if mem.get("side") is None:
        mem["side"] = 1.0 if l >= 0 else -1.0
    elif d > 0.30 and abs(l) > 0.03:
        mem["side"] = 1.0 if l > 0 else -1.0
    side = mem["side"]

    # Heading error such that walking straight leaves the ball at side*OFF
    err = bearing - side * math.asin(clip(OFF / max(d, 0.045), 0.0, 1.0))
    err = math.atan2(math.sin(err), math.cos(err))

    def turn(head):
        w = clip(1.8 * err, -1.1, 1.1)
        if abs(w) < 0.5:
            w = math.copysign(0.5, w)
        return out(wz=w, head=head)

    # ---------- far approach ----------
    if d > 0.27:
        if d > 0.33:
            mem["looked"] = False
            mem["look_t"] = None
        head = clip(math.atan2(0.17, d) + 0.08, 0.15, 0.6)
        if age is not None and age > 1.0:
            # vary the tilt to find the ball again
            head = 0.6 if int(t / 0.8) % 2 else 0.25
        if age is not None and age > 2.5 and abs(err) < 0.4:
            return out(head=head)
        if abs(err) > 0.45:
            return turn(head)
        v = 0.20 if d > 0.42 else 0.13
        return out(vx=v, wz=clip(2.0 * err, -0.8, 0.8), head=head)

    # ---------- one stop to refresh the ball position ----------
    if not mem.get("looked") and d > 0.15:
        if mem.get("look_t") is None:
            mem["look_t"] = t
        waited = t - mem["look_t"]
        fresh = age is not None and age < 0.25
        if (waited >= 0.6 and fresh) or waited >= 1.6:
            mem["looked"] = True
        else:
            return out(head=0.6 if waited < 1.0 else 0.4)

    # ---------- final approach ----------
    head = 0.6 if d > 0.125 else 0.0
    if d < D_MIN or f < 0.0:
        mem["back"] = t
        return out(vx=-0.14, head=0.6)
    if d <= D_MAX:
        return turn(head)
    if abs(err) > 0.28:
        return turn(head)
    return out(vx=0.10, wz=clip(2.0 * err, -0.6, 0.6), head=head)
