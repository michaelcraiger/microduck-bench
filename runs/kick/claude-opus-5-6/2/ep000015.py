import math

# Version 4 did not fail: it kicked successfully in all three attempts, so its
# method is kept: take the ball position from sightings at 0.24 m or more, freeze
# it there, walk the last part on odometry with a level head, stop, check, kick.
# Attempt 1 was slow (35 s), for two reasons visible in its trace:
# 1) The first stop ended too close (0.05 m), so no kick was allowed. The stop
#    distance is now a few millimetres longer; stopping short is easy to correct.
# 2) Backing up from standstill did nothing for about 3 s, twice, even at -0.30.
#    It only started once a turn command was added. That turn now comes after
#    about 1 s when walking backwards.


def act(obs, mem):
    OFF = 0.042          # desired sideways ball offset at the kick
    BLIND = 0.235        # closer than this, camera distances are not used
    WALK_HEAD = 0.45     # lowest head position while walking
    BACK_TO = 0.35       # distance to back up to for a clean view
    FAR = 1.2            # longer readings are most likely a half-hidden near ball
    t = obs["time_s"]
    x, y, yaw = obs["x_m"], obs["y_m"], obs["yaw_rad"]

    def clamp(a, lo, hi):
        return max(lo, min(hi, a))

    def wrap(a):
        return math.atan2(math.sin(a), math.cos(a))

    if "mode" not in mem:
        mem.update(mode="search", t0=t, side=0, last=None, v=0.0, w=0.0,
                   ball=None, seen=-99.0, count=0, jump=0, far=0,
                   far_ok=False, blind=False, blind_t=0.0, boost=False,
                   stall=0, turning=False, sdir=1.0, kicked=False,
                   kicks=0, fails=0, k=0.2, stop=None, start=(x, y))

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
        return {"vx": clamp(vx, -0.3, 0.3), "wz": clamp(wz, -1.5, 1.5),
                "head_down": clamp(head, 0.0, 0.6), "kick": kick}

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
            if sgn < 0:
                # backwards the gait needs a turn command to get started
                if mem["stall"] > 5:
                    wz = 1.0 if (mem["stall"] // 6) % 2 else -1.0
            elif mem["stall"] > 14:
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

    def back_up():
        set_mode("back")
        mem["start"] = (x, y)
        mem["blind"] = False
        mem["jump"] = 0
        mem["far"] = 0
        mem["fails"] = 0
        mem["stop"] = None
        return walk(-0.20, 0.0, 0.3)

    def relative():
        dx = mem["ball"][0] - x
        dy = mem["ball"][1] - y
        c, s_ = math.cos(yaw), math.sin(yaw)
        return dx * c + dy * s_, -dx * s_ + dy * c

    if obs["kicking"]:
        return stand(0.0)

    if mem["kicked"]:
        # in control again: the kick missed or was too weak, get a clean view
        mem["kicked"] = False
        mem["far_ok"] = False
        return back_up()

    # ---------- backing up (camera ignored) ----------
    if mem["mode"] == "back":
        el = t - mem["t0"]
        gone = math.hypot(x - mem["start"][0], y - mem["start"][1])
        if mem["ball"] is not None:
            bf, bl = relative()
            done = math.hypot(bf, bl) > BACK_TO and gone > 0.05
        else:
            done = gone > 0.24
        if done or gone > 0.32 or el > 5.0:
            if mem["ball"] is not None:
                mem["sdir"] = -1.0 if relative()[1] < 0 else 1.0
            mem["ball"] = None
            mem["side"] = 0
            set_mode("look")
        else:
            return walk(-0.20, 0.0, 0.3)

    # ---------- ball estimate in the odometry frame ----------
    of, ol = obs["ball_forward_m"], obs["ball_left_m"]
    usable = (obs["ball_visible"] and of is not None and ol is not None
              and mem["mode"] in ("go", "look", "search")
              and not mem["blind"])
    if mem["mode"] == "look" and t - mem["t0"] < 0.5:
        usable = False           # let body and head come to rest first
    if usable:
        od = math.hypot(of, ol)
        bx = x + of * math.cos(yaw) - ol * math.sin(yaw)
        by = y + of * math.sin(yaw) + ol * math.cos(yaw)
        if od > FAR and not mem["far_ok"]:
            mem["far"] += 1
            if mem["far"] >= 3:
                # probably a near ball behind the beak; if it still reads far
                # after backing up, believe it
                mem["far_ok"] = True
                return back_up()
        elif mem["ball"] is None:
            mem["ball"] = (bx, by)
            mem["seen"] = t
            mem["count"] = 1
            mem["jump"] = 0
            mem["far"] = 0
        else:
            pf, pl = relative()
            pd = math.hypot(pf, pl)
            gx, gy = mem["ball"]
            gap = math.hypot(bx - gx, by - gy)
            if pd >= BLIND:
                if gap < max(0.08, 0.25 * pd):
                    a = 0.5
                    if abs(w) > 0.5 or (pd < 0.30 and od > pd):
                        a = 0.3
                    mem["ball"] = (gx + a * (bx - gx), gy + a * (by - gy))
                    mem["seen"] = t
                    mem["count"] += 1
                    mem["jump"] = 0
                    mem["far"] = 0
                else:
                    mem["jump"] += 1
                    if pd < 0.36 and od > pd:
                        # reads too far although near: partly hidden ball
                        if mem["jump"] >= 3:
                            return back_up()
                    elif mem["jump"] >= 2:
                        mem["ball"] = (bx, by)
                        mem["seen"] = t
                        mem["count"] = 1
                        mem["jump"] = 0

    known = mem["ball"] is not None

    # ---------- stand still and look ----------
    if mem["mode"] == "look":
        el = t - mem["t0"]
        if known and mem["count"] >= 2 and mem["seen"] > mem["t0"] + 0.4:
            set_mode("go")
        elif el > 2.8:
            if known:
                mem["sdir"] = -1.0 if relative()[1] < 0 else 1.0
            mem["ball"] = None
            known = False
            set_mode("search")
        else:
            return stand(0.45 if el < 1.2 else (0.25 if el < 2.0 else 0.6))

    # ---------- search ----------
    if mem["mode"] == "search":
        if known:
            mem["side"] = 0
            set_mode("go")
        else:
            k = int((t - mem["t0"]) / 9.5) % 3
            return turn(mem["sdir"], 1.5, (0.35, 0.45, 0.2)[k])

    if not known:
        set_mode("search")
        return turn(mem["sdir"], 1.5, 0.35)

    f, l = relative()
    d = math.hypot(f, l)
    age = t - mem["seen"]
    goal = (0.088, 0.080, 0.094)[mem["kicks"] % 3]

    # ---------- stopped at the ball: check on odometry and kick ----------
    if mem["mode"] == "settle":
        el = t - mem["t0"]
        if el < 1.2 or (abs(v) > 0.03 and el < 2.4):
            return stand(0.0)
        if mem["stop"] is not None:
            # learn how far the robot travels after the stop command
            sf, sv = mem["stop"]
            if sv > 0.05:
                mem["k"] = (0.5 * mem["k"] +
                            0.5 * clamp((sf - f) / sv, 0.0, 0.5))
            mem["stop"] = None
        m = 0.006 if t > 48.0 else 0.0
        if (0.056 - m <= f <= 0.106 + m and
                0.019 - m <= abs(l) <= 0.066 + m):
            mem["kicked"] = True
            mem["kicks"] += 1
            return stand(0.0, "left" if l > 0 else "right")
        mem["fails"] += 1
        if f > 0.106 + m and mem["fails"] < 4:
            set_mode("go")       # stopped short: a little further
        else:
            return back_up()

    # ---------- approach ----------
    if not mem["blind"]:
        if age > (2.0 if d < 0.35 else 2.5):
            mem["count"] = 0
            set_mode("look")
            return stand(0.45)
        if d < BLIND:
            mem["blind"] = True  # freeze the ball position from here on
            mem["blind_t"] = t
    elif t - mem["blind_t"] > 9.0:
        return back_up()

    if mem["side"] == 0 or (d > 0.35 and abs(l) > 0.06):
        mem["side"] = 1 if l >= 0 else -1
    s = mem["side"]
    bearing = math.atan2(l, f)
    want = s * math.asin(clamp(OFF / max(d, 0.05), 0.0, 0.8))
    err = wrap(bearing - want)

    if mem["blind"]:
        head = 0.0
    else:
        head = clamp(math.atan2(0.18, max(d, 0.05)) + 0.03, 0.18, WALK_HEAD)
        if age > 0.9 and d > 0.35:
            head = clamp(head + (0.12 if int(t / 0.8) % 2 else -0.12),
                         0.15, WALK_HEAD)

    # too close for turning or stepping: make room first
    if d < 0.20 and (f < 0.050 or abs(err) > 0.65):
        return back_up()

    # stop so that the coasting ends at the kicking distance
    if d < 0.22 and f - (mem["k"] + 0.1) * max(v, 0.0) <= goal:
        set_mode("settle")
        mem["stop"] = (f, v)
        return stand(0.0)

    near = d < 0.33
    enter = 0.22 if near else 0.45
    leave = 0.08 if near else 0.14
    if d < 0.17:
        mem["turning"] = False   # turning here could knock the ball away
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
