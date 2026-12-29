import math

# Why version 1 failed, as read from the traces:
# 1) The gait does not start from standstill with a small command (0.15-0.23 gave
#    nothing for seconds, about 0.27-0.30 did start it), but once walking it keeps
#    going at 0.18. Stopping at 0.28 m for a look therefore caused the stall.
# 2) With a level head the beak hides the bottom of a near ball, so its distance is
#    read far too long (0.27 m became 0.4, then 1.75 m). The robot then chased a
#    phantom ball, probably pushed the real one, and lost time searching.
# Now: walk in without stopping, start with a strong command, keep an own ball
# estimate that ignores sightings taken with the head too high for a near ball,
# and check the ball with the head fully down before levelling it for the kick.


def act(obs, mem):
    OFF = 0.042          # desired sideways ball offset at the kick
    F_GOAL = 0.081       # desired forward ball distance at the kick
    WALK_HEAD = 0.45     # lowest head position while walking
    BACK_TO = 0.28
    t = obs["time_s"]
    x, y, yaw = obs["x_m"], obs["y_m"], obs["yaw_rad"]

    def clamp(v, lo, hi):
        return max(lo, min(hi, v))

    def wrap(a):
        return math.atan2(math.sin(a), math.cos(a))

    if "mode" not in mem:
        mem.update(mode="search", t0=t, side=0, last=None, v=0.0, w=0.0,
                   ball=None, seen=-99.0, moved=-99.0, jump=0, head=0.0,
                   boost=False, stall=0, turning=False, sdir=1.0,
                   kicked=False, backs=0, k=0.25, stop=None)

    # ---------- measured motion (smoothed odometry) ----------
    if mem["last"] is not None:
        lt, lx, ly, lyaw = mem["last"]
        dt = t - lt
        if 0.01 < dt < 1.0:
            vi = ((x - lx) * math.cos(yaw) + (y - ly) * math.sin(yaw)) / dt
            wi = wrap(yaw - lyaw) / dt
            mem["v"] = 0.5 * mem["v"] + 0.5 * vi
            mem["w"] = 0.5 * mem["w"] + 0.5 * wi
        elif dt >= 1.0:
            mem["v"] = mem["w"] = 0.0
    mem["last"] = (t, x, y, yaw)
    v, w = mem["v"], mem["w"]

    # ---------- output helpers ----------
    def out(vx, wz, head, kick=None):
        head = clamp(head, 0.0, 0.6)
        mem["head"] = head
        return {"vx": clamp(vx, -0.3, 0.3), "wz": clamp(wz, -1.5, 1.5),
                "head_down": head, "kick": kick}

    def stand(head, kick=None):
        mem["boost"] = False
        mem["stall"] = 0
        return out(0.0, 0.0, head, kick)

    def walk(vx, wz, head):
        # strong command until the gait really moves, then the wanted speed
        sgn = 1.0 if vx > 0 else -1.0
        along = v * sgn
        if along < 0.025:
            mem["boost"] = True
            mem["stall"] += 1
        elif along > 0.06:
            mem["boost"] = False
            mem["stall"] = 0
        head = min(head, WALK_HEAD)
        if mem["boost"]:
            vx = 0.30 * sgn
            if mem["stall"] > 6:
                head = 0.0
            if mem["stall"] > 14:
                wz = 1.0 if (mem["stall"] // 5) % 2 else -1.0
        return out(vx, wz, head)

    def turn(direction, mag, head):
        mem["boost"] = False
        mem["stall"] = 0
        if w * direction < 0.15:
            mag = 1.5
        return out(0.0, mag * direction, min(head, WALK_HEAD))

    def set_mode(m):
        mem["mode"] = m
        mem["t0"] = t
        mem["turning"] = False
        mem["boost"] = False
        mem["stall"] = 0

    if obs["kicking"]:
        return stand(0.0)

    if mem["kicked"]:
        # in control again after a kick: the ball may be anywhere, look again
        mem["kicked"] = False
        mem["ball"] = None
        mem["side"] = 0
        mem["backs"] = 0
        set_mode("look")

    # ---------- own ball estimate in the odometry frame ----------
    def relative():
        dx = mem["ball"][0] - x
        dy = mem["ball"][1] - y
        c, s_ = math.cos(yaw), math.sin(yaw)
        return dx * c + dy * s_, -dx * s_ + dy * c

    of, ol = obs["ball_forward_m"], obs["ball_left_m"]
    if obs["ball_visible"] and of is not None and ol is not None:
        head_now = min(obs["head_down"], mem["head"])
        if mem["ball"] is None or t - mem["seen"] > 5.0:
            trust = head_now >= 0.12
        else:
            pf, pl = relative()
            pd = max(0.03, math.hypot(pf, pl))
            trust = (head_now >= 0.55 or
                     math.atan2(0.18, pd) - head_now < 0.55)
        if trust:
            bx = x + of * math.cos(yaw) - ol * math.sin(yaw)
            by = y + of * math.sin(yaw) + ol * math.cos(yaw)
            if mem["ball"] is None or t - mem["seen"] > 5.0:
                mem["ball"] = (bx, by)
                mem["seen"] = t
                mem["jump"] = 0
            else:
                gx, gy = mem["ball"]
                gap = math.hypot(bx - gx, by - gy)
                if gap < 0.10:
                    mem["ball"] = (0.4 * gx + 0.6 * bx, 0.4 * gy + 0.6 * by)
                    mem["seen"] = t
                    mem["jump"] = 0
                    if gap > 0.025:
                        mem["moved"] = t
                else:
                    # a big jump must be seen twice before it is believed
                    mem["jump"] += 1
                    if mem["jump"] >= 2:
                        mem["ball"] = (bx, by)
                        mem["seen"] = t
                        mem["moved"] = t
                        mem["jump"] = 0

    known = mem["ball"] is not None
    if known:
        f, l = relative()
        d = math.hypot(f, l)
        age = t - mem["seen"]
    else:
        f = l = d = None
        age = 99.0

    # ---------- backing up ----------
    if mem["mode"] == "back":
        el = t - mem["t0"]
        if el > 5.0 or (el > 0.4 and known and d > BACK_TO):
            mem["side"] = 0
            set_mode("go" if known and age < 1.0 else "look")
        else:
            return walk(-0.20, 0.0, WALK_HEAD)

    # ---------- stand still and look down ----------
    if mem["mode"] == "look":
        el = t - mem["t0"]
        if known and mem["seen"] > mem["t0"] + 0.3:
            set_mode("go")
        elif el > 2.4:
            if known and d < 0.30 and mem["backs"] < 2:
                mem["backs"] += 1
                set_mode("back")
                return walk(-0.20, 0.0, WALK_HEAD)
            set_mode("search")
            mem["sdir"] = -1.0 if (known and l < 0) else 1.0
            mem["ball"] = None
            known = False
        else:
            return stand(0.6 if el < 1.4 else 0.35)

    # ---------- search ----------
    if mem["mode"] == "search":
        if known:
            mem["side"] = 0
            mem["backs"] = 0
            set_mode("go")
        else:
            k = int((t - mem["t0"]) / 9.5) % 3
            return turn(mem["sdir"], 1.5, (0.35, 0.45, 0.2)[k])

    if not known:
        set_mode("search")
        return turn(mem["sdir"], 1.5, 0.35)

    # ---------- stopped at the ball: check, level the head, kick ----------
    late = t > 48.0
    m = 0.005 if late else 0.0
    in_window = (0.058 - m <= f <= 0.104 + m and
                 0.021 - m <= abs(l) <= 0.064 + m)

    if mem["mode"] == "settle":
        el = t - mem["t0"]
        if el < 1.0:
            return stand(0.6)
        if mem["stop"] is not None:
            # learn how far the robot travels after the stop command
            sx, sy, sv = mem["stop"]
            if sv > 0.05:
                gone = math.hypot(x - sx, y - sy)
                mem["k"] = (0.5 * mem["k"] +
                            0.5 * clamp(gone / sv, 0.05, 0.6))
            mem["stop"] = None
        if mem["seen"] < mem["t0"] + 0.4 and el < 1.6:
            return stand(0.6)
        if t - mem["moved"] < 0.7 and el < 4.0:
            return stand(0.6)
        if in_window:
            set_mode("level")
            return stand(0.0)
        if f > 0.104 + m:
            mem["side"] = 0
            set_mode("go")
        else:
            set_mode("back")
            return walk(-0.20, 0.0, WALK_HEAD)

    if mem["mode"] == "level":
        if t - mem["t0"] < 0.75:
            return stand(0.0)
        if in_window:
            mem["kicked"] = True
            return stand(0.0, "left" if l > 0 else "right")
        set_mode("back")
        return walk(-0.20, 0.0, WALK_HEAD)

    # ---------- approach ----------
    if age > (4.0 if d < 0.35 else 2.5):
        set_mode("look")
        return stand(0.6)

    if mem["side"] == 0 or (d > 0.35 and abs(l) > 0.06):
        mem["side"] = 1 if l >= 0 else -1
    s = mem["side"]
    bearing = math.atan2(l, f)
    want = s * math.asin(clamp(OFF / max(d, 0.05), 0.0, 0.8))
    err = wrap(bearing - want)

    head = clamp(math.atan2(0.18, max(d, 0.05)) + 0.03, 0.18, WALK_HEAD)
    if age > 0.9 and d > 0.35:
        head = clamp(head + (0.12 if int(t / 0.8) % 2 else -0.12),
                     0.15, WALK_HEAD)

    # too close for turning or stepping: make room first
    if d < 0.20 and (f < 0.050 or abs(err) > 0.65):
        set_mode("back")
        return walk(-0.20, 0.0, WALK_HEAD)

    # stop so that the coasting ends at the kicking distance
    if d < 0.20 and f - mem["k"] * max(v, 0.0) <= F_GOAL:
        set_mode("settle")
        mem["stop"] = (x, y, v)
        return stand(0.6)

    near = d < 0.32
    enter = 0.30 if near else 0.50
    leave = 0.10 if near else 0.15
    if d < 0.17:
        mem["turning"] = False       # turning here could knock the ball away
    elif mem["turning"]:
        # allow for the turn that continues after the command changes
        e = err - 0.25 * w
        if abs(err) < leave or e * err <= 0:
            mem["turning"] = False
    elif abs(err) > enter:
        mem["turning"] = True

    if mem["turning"]:
        return turn(1.0 if err > 0 else -1.0,
                    clamp(0.8 + 0.8 * abs(err), 0.95, 1.5), head)

    # weak steering commands are ignored by the gait, so add an offset
    if abs(err) < 0.05:
        wz = 0.0
    else:
        wz = clamp(2.0 * err + (0.45 if err > 0 else -0.45), -1.1, 1.1)

    vx = 0.24 if d > 0.45 else 0.18
    return walk(vx, wz, head)
