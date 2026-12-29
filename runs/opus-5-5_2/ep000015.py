import math

KF = 0.082        # target ball forward distance at kick (trunk frame)
KL = 0.042        # target lateral offset toward kicking side
TRUST = 0.23      # vision readings closer than this are corrupted by the beak
STANDOFF = 0.31   # stop the visual approach here
VF = 0.25


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def _sgn(v):
    return 1.0 if v >= 0 else -1.0


def _best_side(rl, prev=0):
    if prev != 0 and 0.026 <= rl * prev <= 0.058:
        return prev
    return 1 if rl >= 0 else -1


def act(obs, mem):
    t = obs.get("time_s") or 0.0
    out = {"vx": 0.0, "wz": 0.0, "head_down": 0.0, "kick": None}

    if "init" not in mem:
        mem.update(init=True, state="search", t_state=t, tick=0, yaw_acc=0.0,
                   hist=[], W=None, tW=-99.0, Wk=None, Wk_yaw=0.0, evalk=False,
                   t_ke=-99.0, coast=0.03, gains=[[1.5, 0.22], [1.0, 0.10]],
                   corr_f=0.0, corr_l=0.0, s_dir=1.0, side=0, nud=0, pulses=0,
                   learn_f=None, learn_y=None, w_tick=-9, w_since=t, reposn=0)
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
            mem["evalk"] = mem["Wk"] is not None
            mem["W"] = None
            mem["side"] = 0
            go("postkick")
        mem["t_state"] = t
        mem["t_ke"] = t
        return out

    vis = bool(obs.get("ball_visible"))
    bf = obs.get("ball_forward_m")
    bl = obs.get("ball_left_m")
    age = obs.get("ball_age_s")
    spd = obs.get("ball_speed_mps")
    known = bf is not None and bl is not None
    fresh = known and vis and age is not None and age < 0.3
    fspd = spd if (spd is not None and age is not None and age < 0.5) else None
    d_obs = math.hypot(bf, bl) if known else None

    # ---------------- world estimate from trusted sightings ----------------
    if fresh and d_obs >= TRUST and (fspd is None or fspd < 0.12):
        wx, wy = world(bf, bl)
        W = mem["W"]
        if W is not None and math.hypot(wx - W[0], wy - W[1]) < 0.06:
            mem["W"] = (0.6 * W[0] + 0.4 * wx, 0.6 * W[1] + 0.4 * wy)
        else:
            mem["W"] = (wx, wy)
        mem["tW"] = t

    # ---------------- evaluate last kick ----------------
    W = mem["W"]
    if (mem["evalk"] and W is not None and mem["tW"] > mem["t_ke"] + 0.3
            and t - mem["tW"] < 0.3):
        Wk = mem["Wk"]
        dx = W[0] - Wk[0]
        dy = W[1] - Wk[1]
        mv = math.hypot(dx, dy)
        mem["evalk"] = False
        if mv > 0.3:
            go("done")
        elif mv < 0.05:
            ck = math.cos(mem["Wk_yaw"])
            sk = math.sin(mem["Wk_yaw"])
            df = dx * ck + dy * sk
            dl = -dx * sk + dy * ck
            mem["corr_f"] = _clamp(0.3 * mem["corr_f"] + 0.7 * df, -0.08, 0.08)
            mem["corr_l"] = _clamp(0.3 * mem["corr_l"] + 0.7 * dl, -0.05, 0.05)

    st = mem["state"]
    ti = t - mem["t_state"]

    def rel_eff():
        rf, rl = rel(mem["W"])
        return rf + mem["corr_f"], rl + mem["corr_l"]

    def to_search():
        W0 = mem["W"]
        if W0 is not None:
            mem["s_dir"] = _sgn(rel(W0)[1])
        elif known:
            mem["s_dir"] = _sgn(bl)
        mem.pop("s_yaw0", None)
        go("search")

    def enter_repos():
        rl0 = 0.0
        if mem["W"] is not None:
            rl0 = rel(mem["W"])[1]
        elif known:
            rl0 = bl
        mem["r_dir"] = -_sgn(rl0)
        mem["r_y0"] = mem["yaw_acc"]
        mem["r_ph"] = 0
        mem["reposn"] += 1
        go("repos")

    def enter_standoff():
        mem["so"] = "wait"
        mem["so_t"] = t
        mem["pulses"] = 0
        go("standoff")

    def enter_walk():
        mem["wk_p0"] = (x, y)
        go("walk")

    def walk_cmd(vx, wz):
        if mem["w_tick"] != tick - 1:
            mem["w_since"] = t
        mem["w_tick"] = tick
        d3, _ = moved(3)
        if d3 < 0.006:
            wz = 0.0
        d10, _ = moved(10)
        if t - mem["w_since"] > 2.0 and d10 < 0.02:
            vx = 0.3
            wz = 0.0
        return vx, _clamp(wz, -1.5, 1.5)

    # ---------------- DONE ----------------
    if st == "done":
        out["head_down"] = 0.3
        return out

    # ---------------- POST KICK ----------------
    if st == "postkick":
        out["head_down"] = 0.3 if ti < 1.2 else 0.6
        if fspd is not None and fspd > 0.08 and ti < 5.0:
            return out
        if ti < 2.4:
            return out
        if mem["W"] is not None and t - mem["tW"] < 1.0:
            mem["nud"] = 0
            go("approach")
            return out
        if ti > 3.2 or fresh:
            mem["nud"] = 0
            enter_repos()
        return out

    # ---------------- SEARCH ----------------
    if st == "search":
        if fresh:
            mem.pop("s_yaw0", None)
            if d_obs >= TRUST:
                mem["side"] = 0
                mem["nud"] = 0
                go("approach")
                out["head_down"] = 0.45
                return out
            if mem["reposn"] < 6:
                enter_repos()
                return out
        if "s_yaw0" not in mem:
            mem["s_yaw0"] = mem["yaw_acc"]
        turned = abs(mem["yaw_acc"] - mem["s_yaw0"])
        rev = int(turned / (2 * math.pi))
        out["head_down"] = (0.38, 0.52, 0.25)[rev % 3]
        out["wz"] = 1.5 * mem["s_dir"]
        return out

    # ---------------- REPOSITION (turn away, walk out, search back) ----------------
    if st == "repos":
        out["head_down"] = 0.45
        if mem["r_ph"] == 0:
            if abs(mem["yaw_acc"] - mem["r_y0"]) < 1.2 and ti < 3.5:
                out["wz"] = 1.5 * mem["r_dir"]
                return out
            mem["r_ph"] = 1
            mem["r_t1"] = t
            mem["r_p1"] = (x, y)
            return out
        p1 = mem["r_p1"]
        trav = math.hypot(x - p1[0], y - p1[1])
        if trav < 0.18 and t - mem["r_t1"] < 4.0:
            out["vx"], out["wz"] = walk_cmd(VF, 0.0)
            return out
        mem["s_dir"] = -mem["r_dir"]
        mem.pop("s_yaw0", None)
        go("search")
        return out

    if mem["W"] is None:
        if fresh and d_obs < TRUST:
            enter_repos()
        else:
            to_search()
        return out

    # ---------------- APPROACH ----------------
    if st == "approach":
        if t - mem["tW"] > 3.0:
            rf0, rl0 = rel(mem["W"])
            if rf0 > 0.2 or t - mem["tW"] > 8.0:
                to_search()
                return out
        rf, rl = rel(mem["W"])
        d = math.hypot(rf, rl)
        if fspd is not None and fspd > 0.1 and d < 0.5:
            out["head_down"] = 0.5
            return out
        if d > 0.6:
            out["head_down"] = 0.3
        elif d > 0.4:
            out["head_down"] = 0.45
        else:
            out["head_down"] = 0.6
        if d <= STANDOFF and rf > 0.12:
            enter_standoff()
            return out
        if d < 0.25 and rf <= 0.12:
            enter_repos()
            return out
        if d < 0.5:
            mem["side"] = _best_side(rl, mem["side"])
        else:
            mem["side"] = 0
        e = rl + mem["corr_l"] - mem["side"] * KL
        if rf > 0:
            eb = math.atan2(e, max(rf - 0.2, 0.1))
        else:
            eb = math.atan2(rl, rf)
        if abs(eb) > 0.45 or rf <= 0.0:
            out["wz"] = 1.5 * _sgn(eb)
            return out
        wz = _clamp(2.5 * eb, -1.2, 1.2)
        if abs(eb) < 0.07:
            wz = 0.0
        elif abs(wz) < 0.5:
            wz = 0.5 * _sgn(wz)
        out["vx"], out["wz"] = walk_cmd(VF, wz)
        return out

    # ---------------- STANDOFF (stop, align by turn pulses) ----------------
    if st == "standoff":
        out["head_down"] = 0.6
        at = t - mem["so_t"]
        if mem["so"] == "turn":
            if tick - mem["y_tick0"] < 1:
                out["wz"] = mem["y_sgn"] * mem["y_mag"]
                return out
            mem["so"] = "wait"
            mem["so_t"] = t
            mem["learn_y"] = True
            return out
        if at < 0.8 or (not stopped() and at < 2.5):
            return out
        if mem["learn_y"]:
            dy = abs(mem["yaw_acc"] - mem["y0"])
            for g in mem["gains"]:
                if g[0] == mem["y_mag"]:
                    g[1] = _clamp(0.5 * g[1] + 0.5 * dy, 0.01, 0.6)
            mem["learn_y"] = None
        if t - mem["tW"] > 1.5 and at < 1.6:
            return out  # give vision a moment
        if t - mem["tW"] > 10.0:
            to_search()
            return out
        rf, rl = rel(mem["W"])
        d = math.hypot(rf, rl)
        if d > 0.42 or rf > 0.40:
            go("approach")
            return out
        if rf < 0.10:
            go("settle")
            return out
        rle = rl + mem["corr_l"]
        side = _best_side(rle, mem["side"])
        mem["side"] = side
        e = rle - side * KL
        tol = 0.012 if mem["pulses"] < 3 else 0.02
        if abs(e) <= tol or mem["pulses"] >= 6:
            mem["nud"] = 0
            enter_walk()
            return out
        th = abs(math.atan2(e, max(rf, 0.1)))
        best = None
        for g in mem["gains"]:
            if best is None or abs(g[1] - th) < abs(best[1] - th):
                best = g
        if th < 0.5 * best[1] and abs(e) < 0.025:
            mem["nud"] = 0
            enter_walk()
            return out
        mem["pulses"] += 1
        mem["so"] = "turn"
        mem["so_t"] = t
        mem["y0"] = mem["yaw_acc"]
        mem["y_tick0"] = tick
        mem["y_mag"] = best[0]
        mem["y_sgn"] = _sgn(e)
        out["wz"] = mem["y_sgn"] * mem["y_mag"]
        return out

    # ---------------- WALK (blind straight leg to kick spot) ----------------
    if st == "walk":
        rf, rl = rel_eff()
        out["head_down"] = 0.6 if rf > 0.26 else 0.0
        side = mem["side"] if mem["side"] != 0 else _best_side(rl)
        mem["side"] = side
        p0 = mem.get("wk_p0", (x, y))
        trav = math.hypot(x - p0[0], y - p0[1])
        thr = KF + mem["coast"]
        if rf <= thr or rf < 0.06 or ti > 6.0:
            mem["learn_f"] = (x, y, yaw)
            go("settle")
            return out
        vx = VF
        if ti > 2.0 and trav < 0.01:
            vx = 0.3
        e = rl - side * KL
        wz = 0.0
        if ti > 0.8 and trav > 0.02 and abs(e) > 0.015 and rf > 0.13:
            wz = 0.6 * _sgn(e)
        out["vx"], out["wz"] = vx, wz
        return out

    # ---------------- SETTLE (stop, decide) ----------------
    if st == "settle":
        out["head_down"] = 0.0
        if ti < 1.0 or (not stopped() and ti < 3.0):
            return out
        lf = mem["learn_f"]
        if lf is not None:
            sx, sy, syaw = lf
            co = (x - sx) * math.cos(syaw) + (y - sy) * math.sin(syaw)
            mem["coast"] = _clamp(0.5 * mem["coast"] + 0.5 * co, 0.0, 0.08)
            mem["learn_f"] = None
        rf, rl = rel_eff()
        side = _best_side(rl, mem["side"])
        mem["side"] = side
        e = rl - side * KL
        if rf > 0.22:
            go("approach")
            return out
        if rf > 0.122 and mem["nud"] < 2 and abs(e) < 0.035:
            mem["nud"] += 1
            enter_walk()
            return out
        if rf < 0.035 or abs(rl) > 0.10:
            enter_repos()
            return out
        go("kickprep")
        return out

    # ---------------- KICK PREP ----------------
    if st == "kickprep":
        out["head_down"] = 0.0
        if ti > 3.5:
            enter_repos()
            return out
        hd = obs.get("head_down") or 0.0
        if hd > 0.05 or not stopped():
            return out
        if fspd is not None and fspd > 0.03:
            return out
        mem["Wk"] = mem["W"]
        mem["Wk_yaw"] = yaw
        side = mem["side"] if mem["side"] != 0 else 1
        out["kick"] = "left" if side > 0 else "right"
        return out

    to_search()
    return out
