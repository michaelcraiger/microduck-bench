import math

KF = 0.082        # target ball forward distance at kick (trunk frame)
KL = 0.042        # target lateral offset toward kicking side
VF = 0.25
STANDOFF = 0.23   # stop-walking threshold during approach (vision reliable here)


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def _sgn(v):
    return 1.0 if v >= 0 else -1.0


def act(obs, mem):
    t = obs.get("time_s", 0.0) or 0.0
    out = {"vx": 0.0, "wz": 0.0, "head_down": 0.0, "kick": None}

    if "init" not in mem:
        mem["init"] = True
        mem["state"] = "search"
        mem["t_state"] = t
        mem["tick"] = 0
        mem["yaw_acc"] = 0.0
        mem["hist"] = []
        mem["coast_f"] = 0.03
        mem["coast_y"] = 0.10
        mem["s_dir"] = 1.0
        mem["side"] = 0
        mem["trust_vis"] = True
        mem["pending_eval"] = False
        mem["Wk"] = None
        mem["W0"] = None
        mem["w_tick"] = -9
        mem["w_since"] = t
        mem["learn_f"] = None
        mem["learn_y"] = None
        mem["nud"] = 0
        mem["tp"] = 0
        mem["pulses"] = 0
    mem["tick"] += 1
    tick = mem["tick"]

    x = obs.get("x_m") or 0.0
    y = obs.get("y_m") or 0.0
    yaw = obs.get("yaw_rad") or 0.0
    if "last_yaw" in mem:
        mem["yaw_acc"] += _wrap(yaw - mem["last_yaw"])
    mem["last_yaw"] = yaw
    mem["hist"].append((x, y, mem["yaw_acc"]))
    if len(mem["hist"]) > 20:
        mem["hist"].pop(0)
    c = math.cos(yaw)
    s = math.sin(yaw)

    def moved(n):
        h = mem["hist"]
        if len(h) <= n:
            return 0.0, 0.0
        a = h[-1 - n]
        b = h[-1]
        return math.hypot(b[0] - a[0], b[1] - a[1]), abs(b[2] - a[2])

    def stopped():
        if len(mem["hist"]) < 4:
            return False
        d, yy = moved(2)
        return d < 0.004 and yy < 0.03

    def world(f, l):
        return (x + f * c - l * s, y + f * s + l * c)

    def rel(W):
        dx = W[0] - x
        dy = W[1] - y
        return dx * c + dy * s, -dx * s + dy * c

    def go(st):
        mem["state"] = st
        mem["t_state"] = t

    # ---------------- KICK IN PROGRESS ----------------
    if obs.get("kicking"):
        if mem["state"] != "postkick":
            mem["pending_eval"] = True
            mem["side"] = 0
            go("postkick")
        mem["t_state"] = t
        return out

    vis = bool(obs.get("ball_visible"))
    bf = obs.get("ball_forward_m")
    bl = obs.get("ball_left_m")
    age = obs.get("ball_age_s")
    spd = obs.get("ball_speed_mps")
    known = bf is not None and bl is not None
    fresh = known and vis and age is not None and age < 0.3
    fspd = spd if (spd is not None and age is not None and age < 0.5) else None

    st = mem["state"]
    ti = t - mem["t_state"]

    # ---------------- evaluate the last kick ----------------
    if (mem["pending_eval"] and fresh and mem["Wk"] is not None
            and (fspd is None or fspd < 0.05)
            and not (st == "postkick" and ti < 1.0)):
        wb = world(bf, bl)
        mv = math.hypot(wb[0] - mem["Wk"][0], wb[1] - mem["Wk"][1])
        mem["pending_eval"] = False
        if mv > 0.3:
            go("done")
            st = "done"
        elif mv < 0.06:
            # kick missed: switch which position estimate we trust
            mem["trust_vis"] = not mem["trust_vis"]

    def est():
        if not mem["trust_vis"] and mem["W0"] is not None:
            return rel(mem["W0"])
        if known:
            return bf, bl
        if mem["W0"] is not None:
            return rel(mem["W0"])
        return None, None

    def walk(vx, wz):
        if mem["w_tick"] != tick - 1:
            mem["w_since"] = t
        mem["w_tick"] = tick
        d3, _ = moved(3)
        if d3 < 0.006:
            wz = 0.0  # start straight from standstill
        d10, _ = moved(10)
        if t - mem["w_since"] > 2.0 and d10 < 0.02:
            vx = 0.3 if vx > 0 else -0.3
            wz = 0.0
        return vx, _clamp(wz, -1.5, 1.5)

    def enter_align():
        mem["al"] = "wait"
        mem["al_t"] = t
        mem["pulses"] = 0
        go("align")

    def enter_final():
        mem["f_p0"] = (x, y)
        if (mem["trust_vis"] or mem["W0"] is None) and known:
            mem["W0"] = world(bf, bl)
        go("final")

    def enter_backoff():
        mem["b_p0"] = (x, y)
        go("backoff")

    def to_search():
        if known:
            mem["s_dir"] = _sgn(bl)
        mem.pop("s_yaw0", None)
        go("search")

    # ---------------- DONE ----------------
    if st == "done":
        out["head_down"] = 0.3
        return out

    # ---------------- POST KICK ----------------
    if st == "postkick":
        out["head_down"] = 0.5
        if ti < 1.0:
            return out
        if fspd is not None and fspd > 0.06 and ti < 5.0:
            return out
        if ti < 2.0:
            return out
        mem["nud"] = 0
        mem["tp"] = 0
        if fresh and bf >= 0.15:
            go("approach")
        else:
            enter_backoff()
        return out

    # ---------------- SEARCH ----------------
    if st == "search":
        if fresh:
            mem.pop("s_yaw0", None)
            mem["side"] = 0
            go("approach")
            out["head_down"] = 0.45
            return out
        if "s_yaw0" not in mem:
            mem["s_yaw0"] = mem["yaw_acc"]
        turned = abs(mem["yaw_acc"] - mem["s_yaw0"])
        rev = int(turned / (2 * math.pi))
        out["head_down"] = (0.38, 0.52, 0.25)[rev % 3]
        out["wz"] = 1.5 * mem["s_dir"]
        return out

    # ---------------- BACKOFF ----------------
    if st == "backoff":
        out["head_down"] = 0.6
        p0 = mem.get("b_p0", (x, y))
        trav = math.hypot(x - p0[0], y - p0[1])
        if fresh and bf >= 0.19 and ti > 0.6:
            enter_align()
            return out
        if trav >= 0.15 or ti > 5.0:
            enter_align()
            return out
        if ti > 2.5 and trav < 0.015:
            mem["e_dir"] = -_sgn(bl) if known else 1.0
            mem["e_y0"] = mem["yaw_acc"]
            mem["e_ph"] = 0
            go("escape")
            return out
        out["vx"] = -0.3
        return out

    # ---------------- ESCAPE (backward gait stalled) ----------------
    if st == "escape":
        out["head_down"] = 0.45
        if mem["e_ph"] == 0:
            if abs(mem["yaw_acc"] - mem["e_y0"]) < 1.1 and ti < 4.0:
                out["wz"] = 1.5 * mem["e_dir"]
                return out
            mem["e_ph"] = 1
            mem["e_t1"] = t
            return out
        if t - mem["e_t1"] < 2.0:
            out["vx"], out["wz"] = walk(VF, 0.0)
            return out
        mem["s_dir"] = -mem["e_dir"]
        mem.pop("s_yaw0", None)
        go("search")
        return out

    # ---------------- ALIGN (turn in place at standoff) ----------------
    if st == "align":
        out["head_down"] = 0.6
        at = t - mem.get("al_t", t)
        if mem.get("al") == "turn":
            turned = abs(mem["yaw_acc"] - mem["y0"])
            if (turned >= mem["y_tgt"] - mem["coast_y"] and tick > mem["y_tick0"]) or at > 3.0:
                mem["learn_y"] = mem["yaw_acc"]
                mem["al"] = "wait"
                mem["al_t"] = t
                return out
            out["wz"] = 1.5 * mem["y_sgn"]
            return out
        if at < 0.8 or (not stopped() and at < 2.5):
            return out
        if mem["learn_y"] is not None:
            co = abs(mem["yaw_acc"] - mem["learn_y"])
            mem["coast_y"] = _clamp(0.5 * mem["coast_y"] + 0.5 * co, 0.0, 0.3)
            mem["learn_y"] = None
        if not fresh:
            if at < 2.0:
                return out
            if known and bf < 0.16 and abs(bl) < 0.12:
                go("settle")
                return out
            to_search()
            return out
        rf, rl = bf, bl
        if rf > 0.28:
            go("approach")
            return out
        if rf < 0.13:
            go("settle")
            return out
        side = 1 if rl >= 0 else -1
        mem["side"] = side
        err = rl - side * KL
        tol = 0.012 if mem["pulses"] < 4 else 0.02
        if abs(err) <= tol or mem["pulses"] >= 7:
            mem["nud"] = 0
            mem["tp"] = 0
            mem["W0"] = world(rf, rl)
            enter_final()
            return out
        mem["pulses"] += 1
        mem["al"] = "turn"
        mem["al_t"] = t
        mem["y0"] = mem["yaw_acc"]
        mem["y_tick0"] = tick
        mem["y_tgt"] = abs(math.atan2(err, rf))
        mem["y_sgn"] = _sgn(err)
        out["wz"] = 1.5 * mem["y_sgn"]
        return out

    # ---------------- FINAL (straight blind leg to kick spot) ----------------
    if st == "final":
        out["head_down"] = 0.6
        rf, rl = est()
        if rf is None:
            to_search()
            return out
        side = mem["side"] if mem["side"] != 0 else (1 if rl >= 0 else -1)
        mem["side"] = side
        p0 = mem.get("f_p0", (x, y))
        trav = math.hypot(x - p0[0], y - p0[1])
        thr = KF + mem["coast_f"]
        nt = int(round(ti * 5))
        min_ticks = 2 if mem["nud"] > 0 else 0
        stop = False
        if nt >= min_ticks and rf <= thr:
            stop = True
        if ti > 6.0:
            stop = True
        if abs(rl - side * KL) > 0.04 and rf < 0.2 and nt >= 2:
            stop = True
        if stop:
            mem["learn_f"] = (x, y, yaw)
            go("settle")
            return out
        vx = VF
        if ti > 2.0 and trav < 0.01:
            vx = 0.3
        out["vx"] = vx
        return out

    # ---------------- CORRECTION TURN (close to ball) ----------------
    if st == "cturn":
        out["head_down"] = 0.6
        turned = abs(mem["yaw_acc"] - mem["y0"])
        if (turned >= mem["y_tgt"] - mem["coast_y"] and tick > mem["y_tick0"]) or ti > 2.0:
            go("settle")
            return out
        out["wz"] = 1.5 * mem["y_sgn"]
        return out

    # ---------------- SETTLE (stop, estimate, decide) ----------------
    if st == "settle":
        out["head_down"] = 0.6
        if ti < 0.8 or (not stopped() and ti < 2.5):
            return out
        lf = mem["learn_f"]
        if lf is not None:
            sx, sy, syaw = lf
            co = (x - sx) * math.cos(syaw) + (y - sy) * math.sin(syaw)
            mem["coast_f"] = _clamp(0.5 * mem["coast_f"] + 0.5 * co, 0.0, 0.08)
            mem["learn_f"] = None
        rf, rl = est()
        if rf is None:
            to_search()
            return out
        side = 1 if rl >= 0 else -1
        err = rl - side * KL
        if 0.05 <= rf <= 0.115 and 0.012 <= side * rl <= 0.075:
            mem["side"] = side
            go("kickprep")
            return out
        if 0.115 < rf < 0.25 and abs(err) <= 0.03 and mem["nud"] < 3:
            mem["nud"] += 1
            mem["side"] = side
            enter_final()
            return out
        if rf >= 0.25:
            go("approach")
            return out
        if 0.05 <= rf <= 0.13 and abs(err) <= 0.04 and mem["tp"] < 2:
            mem["tp"] += 1
            th = _clamp(err / max(rf, 0.07), -0.5, 0.5)
            mem["y0"] = mem["yaw_acc"]
            mem["y_tick0"] = tick
            mem["y_tgt"] = abs(th)
            mem["y_sgn"] = _sgn(th)
            go("cturn")
            out["wz"] = 1.5 * mem["y_sgn"]
            return out
        enter_backoff()
        return out

    # ---------------- KICK PREP ----------------
    if st == "kickprep":
        out["head_down"] = 0.0
        if ti > 5.0:  # kick never started
            enter_backoff()
            return out
        if ti < 1.0 or (not stopped() and ti < 3.0):
            return out
        if fspd is not None and fspd > 0.03:
            return out
        rf, rl = est()
        if rf is not None:
            mem["Wk"] = world(rf, rl)
        side = mem["side"] if mem["side"] != 0 else 1
        out["kick"] = "left" if side > 0 else "right"
        return out

    # ---------------- APPROACH ----------------
    if not known:
        to_search()
        return out
    if age is not None and age > 3.0 and (bf > 0.16 or abs(bl) > 0.1):
        to_search()
        return out
    if not fresh and bf < 0.16 and abs(bl) < 0.1:
        go("settle")
        return out

    d = math.hypot(bf, bl)
    if fspd is not None and fspd > 0.1 and d < 0.5:
        out["head_down"] = 0.5
        return out

    if d > 0.6:
        out["head_down"] = 0.3
    elif d > 0.38:
        out["head_down"] = 0.45
    else:
        out["head_down"] = 0.6

    if d < 0.5:
        if mem["side"] == 0 or (abs(bl) > 0.06 and _sgn(bl) != mem["side"]):
            mem["side"] = 1 if bl >= 0 else -1
    else:
        mem["side"] = 0
    side = mem["side"]
    e = bl - side * KL

    if 0.1 < bf <= STANDOFF and abs(bl) < 0.12:
        enter_align()
        return out

    if bf > 0.05:
        eb = math.atan2(e, max(bf - KF, 0.08))
    else:
        eb = math.atan2(bl, bf)
    if abs(eb) > 0.45 or bf <= 0.05:
        out["wz"] = 1.5 * _sgn(eb)
        return out

    wz = _clamp(2.5 * eb, -1.2, 1.2)
    if abs(eb) < 0.07:
        wz = 0.0
    elif abs(wz) < 0.5:
        wz = 0.5 * _sgn(wz)
    out["vx"], out["wz"] = walk(VF, wz)
    return out
