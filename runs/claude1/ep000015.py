import math

# Diagnosis: all version 3 and 4 attempts succeeded with a single kick, so the
# search, the approach and the blind last stretch on odometry are kept.
# The weak point left was version 4, attempt 3: it stopped with the ball just
# beyond the strict kick window (0.104-0.112 m) and lost 2.4 s on two tiny steps
# that only made the trunk lean and rock back. The kick from that same spot then
# worked. Changes:
#  - the standing kick window reaches slightly further forward, and the relaxed
#    window is used from the second check instead of the third
#  - after a "too far" check, a lean of the trunk no longer counts as having
#    arrived: the robot has to try to step for a moment first

OFF = 0.042      # wanted sideways ball offset
BLIND = 0.205    # closer than this the camera is not trusted
FAR = 1.3        # sightings beyond this are partial views, not the ball


def act(obs, mem):
    t = obs.get("time_s") or 0.0
    x = obs.get("x_m") or 0.0
    y = obs.get("y_m") or 0.0
    yaw = obs.get("yaw_rad") or 0.0

    def clip(v, lo, hi):
        return max(lo, min(hi, v))

    def wrap(a):
        return math.atan2(math.sin(a), math.cos(a))

    if "state" not in mem:
        mem.update(state="search", t0=t, side=0, hist=[], stalled=True,
                   bst=None, bmode=None, bsign=1.0, turned=0.0, last_yaw=yaw,
                   sdir=1.0, tries=0, post_t=None, turning=False,
                   bw=None, n=0, rej=0, seen=t, blind_t=None)

    if obs.get("kicking"):
        mem["hist"] = []
        mem["stalled"] = True
        mem["bst"] = None
        mem["post_t"] = None
        mem["last_yaw"] = yaw
        return {"vx": 0.0, "wz": 0.0, "head_down": 0.0, "kick": None}

    # ---------- is the robot really moving? ----------
    h = [s for s in mem["hist"] if t - s[0] <= 0.65]
    h.append((t, x, y, yaw))
    mem["hist"] = h
    span = t - h[0][0]
    v = 0.0
    if span >= 0.35:
        dx, dy = x - h[0][1], y - h[0][2]
        v = clip((dx * math.cos(yaw) + dy * math.sin(yaw)) / span, -0.4, 0.4)
        mem["stalled"] = (math.hypot(dx, dy) < 0.015 and
                          abs(wrap(yaw - h[0][3])) < 0.08)
    stalled = mem["stalled"]
    dyaw = wrap(yaw - mem["last_yaw"])
    mem["last_yaw"] = yaw

    def forget():
        mem["bw"] = None
        mem["n"] = 0
        mem["rej"] = 0
        mem["side"] = 0
        mem["tries"] = 0
        mem["blind_t"] = None

    def go(state):
        mem["state"] = state
        mem["t0"] = t
        mem["turning"] = False
        if state == "search":
            mem["turned"] = 0.0
        if state in ("search", "back"):
            forget()

    def stop(head=0.0, kick=None):
        mem["bst"] = None
        mem["bmode"] = None
        return {"vx": 0.0, "wz": 0.0, "head_down": clip(head, 0.0, 0.6),
                "kick": kick}

    def move(vx, wz, head, near=False):
        # strong commands whenever the gait is stuck in its standing state
        mode = "f" if vx > 0 else ("b" if vx < 0 else "t")
        if not stalled:
            mem["bst"] = None
        else:
            if mem["bst"] is None or mem["bmode"] != mode:
                mem["bst"] = t
                mem["bsign"] = 1.0 if wz >= 0 else -1.0
            el = t - mem["bst"]
            if mode == "t":
                wz = math.copysign(1.5, wz)
                if el > 3.0 and not near:
                    vx = 0.2
            else:
                vx = math.copysign(0.3, vx)
                if el > 1.0:
                    k = int((el - 1.0) / (0.6 if near else 1.0))
                    wz = 1.5 * mem["bsign"] * (1.0 if k % 2 == 0 else -1.0)
        mem["bmode"] = mode
        return {"vx": clip(vx, -0.3, 0.3), "wz": clip(wz, -1.5, 1.5),
                "head_down": clip(head, 0.0, 0.6), "kick": None}

    # ---------- own ball estimate, in the odometry frame ----------
    rf = obs.get("ball_forward_m")
    rl = obs.get("ball_left_m")
    age = obs.get("ball_age_s")
    if age is None:
        age = 0.0 if obs.get("ball_visible") else 99.0
    fresh = (bool(obs.get("ball_visible")) and age <= 0.1 and
             rf is not None and rl is not None)
    if fresh:
        rd = math.hypot(rf, rl)
        p = (x + rf * math.cos(yaw) - rl * math.sin(yaw),
             y + rf * math.sin(yaw) + rl * math.cos(yaw))
        b = mem["bw"]
        if rd > FAR:
            pass
        elif b is None:
            if rd >= (0.19 if mem["state"] == "back" else 0.14):
                mem["bw"] = p
                mem["n"] = 1 if rd >= 0.19 else 0
                mem["rej"] = 0
                mem["seen"] = t
        else:
            pd = math.hypot(b[0] - x, b[1] - y)
            if pd >= BLIND:
                gate = 0.06 if pd < 0.3 else 0.08 + 0.25 * pd
                if math.hypot(p[0] - b[0], p[1] - b[1]) <= gate:
                    a = 0.6 if pd > 0.5 else 0.35
                    if mem["n"] < 2:
                        a = 0.8
                    mem["bw"] = (b[0] + a * (p[0] - b[0]),
                                 b[1] + a * (p[1] - b[1]))
                    mem["n"] += 1
                    mem["rej"] = 0
                    mem["seen"] = t
                else:
                    mem["rej"] += 1
                    # a young estimate is no better than the new sighting
                    if mem["rej"] >= (3 if mem["n"] >= 3 else 1):
                        mem["bw"] = p
                        mem["n"] = 1
                        mem["rej"] = 0
                        mem["seen"] = t

    known = mem["bw"] is not None
    f = l = d = bearing = err = fopt = 0.0
    look = 0.35
    if known:
        ax, ay = mem["bw"][0] - x, mem["bw"][1] - y
        f = ax * math.cos(yaw) + ay * math.sin(yaw)
        l = -ax * math.sin(yaw) + ay * math.cos(yaw)
        d = math.hypot(f, l)
        bearing = math.atan2(l, f)
        if mem["side"] == 0 or (d > 0.3 and abs(l) > 0.03):
            mem["side"] = 1 if l >= 0 else -1
        err = wrap(bearing -
                   mem["side"] * math.asin(min(0.95, OFF / max(d, 0.03))))
        fopt = math.sqrt(max(0.0, d * d - OFF * OFF))
        look = clip(math.atan2(0.17, max(d, 0.05)) + 0.08, 0.15, 0.6)
    unseen = t - mem["seen"]

    def note_side():
        if known and abs(l) > 0.02:
            mem["sdir"] = 1.0 if l > 0 else -1.0

    def search():
        note_side()
        go("search")
        return move(0.0, 1.5 * mem["sdir"], 0.32)

    def back():
        note_side()
        go("back")
        return move(-0.25, 0.0, 0.5, True)

    def in_window(far=0.104):
        return 0.060 <= f <= far and 0.019 <= abs(l) <= 0.065

    def turn(e, head, near=False):
        return move(0.0, math.copysign(clip(2.5 * abs(e), 1.0, 1.5), e),
                    head, near)

    # ---------- after a kick: look where the ball went ----------
    if mem["state"] == "post":
        if mem["post_t"] is None:
            mem["post_t"] = t
        el = t - mem["post_t"]
        if el < 1.6:
            return stop(head=0.25 if el < 0.8 else 0.5)
        mem["tries"] = 0
        if known and d > 0.27 and mem["n"] >= 3:
            go("approach")
        elif known and d > 0.27 and unseen < 0.5 and el < 2.8:
            return stop(head=look)
        else:
            return back()

    # ---------- search ----------
    if mem["state"] == "search":
        if known:
            mem["tries"] = 0
            go("approach")
        else:
            mem["turned"] += abs(dyaw)
            turns = mem["turned"] / (2 * math.pi)
            if turns > 1.7 or t - mem["t0"] > 22.0:
                go("wander")
            else:
                head = 0.32 if turns < 1.1 else 0.5
                return move(0.0, 1.5 * mem["sdir"], head)

    if mem["state"] == "wander":
        if known:
            go("approach")
        elif t - mem["t0"] < 2.5:
            return move(0.25, 0.0, 0.3)
        else:
            return search()

    # ---------- back away until the ball can be measured again ----------
    if mem["state"] == "back":
        el = t - mem["t0"]
        if known and d > 0.27 and mem["n"] >= 3:
            go("approach")
        elif el > 6.5 or (not known and el > 4.5):
            return search()
        else:
            return move(-0.25, 0.0, look if known else 0.5, True)

    if not known:
        return search()

    # ---------- fine turn next to the ball ----------
    if mem["state"] == "align":
        if abs(err) < 0.2 or t - mem["t0"] > 4.0:
            go("settle")
            return stop()
        return turn(err, 0.1, True)

    # ---------- stand still, check, kick ----------
    if mem["state"] == "settle":
        el = t - mem["t0"]
        if el < 0.8 or (not stalled and el < 2.0):
            return stop()
        mem["tries"] += 1
        good = in_window(0.110)
        if (not good and mem["tries"] >= 2 and 0.054 <= f <= 0.113 and
                0.015 <= abs(l) <= 0.070):
            good = True
        if good:
            side = "left" if l > 0 else "right"
            note_side()
            go("post")
            mem["post_t"] = None
            forget()
            return stop(kick=side)
        if abs(l) >= 0.015:
            mem["side"] = 1 if l > 0 else -1
            err = wrap(bearing -
                       mem["side"] * math.asin(min(0.95, OFF / max(d, 0.03))))
        if fopt < 0.056 or mem["tries"] > 6:
            return back()
        if fopt > 0.1:
            go("approach")
        else:
            go("align")
            return turn(err, 0.1, True)

    # ---------- approach ----------
    if d < BLIND:
        if mem["blind_t"] is None:
            mem["blind_t"] = t
        # not measured well enough, or stuck here for too long
        if mem["n"] < 3 or t - mem["blind_t"] > 12.0:
            return back()
    else:
        mem["blind_t"] = None
        if unseen > 1.5 and abs(bearing) < 0.35:
            # should be in view but is not: pause, sweep the head, then give up
            if unseen > (3.0 if d < 0.35 else 4.0):
                return back() if d < 0.35 else search()
            return stop(head=look + 0.18 * math.sin(2.5 * t))
        if unseen > 8.0:
            return search()

    if d < 0.2 and f < 0.04:
        return back()

    # in range (small allowance for coasting), or stalled at a kickable spot;
    # right after a "too far" check a mere lean of the trunk does not count
    stuck_ok = stalled and in_window() and t - mem["t0"] > 0.5
    if fopt - 0.1 * max(0.0, v) <= 0.091 or stuck_ok:
        if abs(err) > 0.45 and not in_window():
            go("align")
            return turn(err, 0.1, True)
        go("settle")
        return stop()

    near = d < 0.25
    head = look if d >= BLIND else 0.15

    # turn in place for large errors, with hysteresis
    limit = 0.5 if d > 0.3 else 0.35
    if mem["turning"]:
        if abs(err) < 0.2:
            mem["turning"] = False
    elif abs(err) > limit:
        mem["turning"] = True
    if mem["turning"]:
        return turn(err, head, near)

    vx = 0.25 if d > 0.25 else 0.2
    wz = clip(3.5 * err, -1.1, 1.1)
    if abs(err) > 0.05 and abs(wz) < 0.35:
        wz = math.copysign(0.35, err)
    return move(vx, wz, head, near)
