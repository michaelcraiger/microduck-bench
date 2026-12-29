import math


def act(obs, mem):
    t = obs["time_s"]
    rot = obs["rotation_deg"]
    rate = obs["rate_dps"]
    acc = obs["accel_g"]

    def clip(x, lo, hi):
        return max(lo, min(hi, x))

    if "phase" not in mem:
        mem["phase"] = "settle"
        mem["t0"] = t

    def go(name):
        mem["phase"] = name
        mem["t0"] = t

    STAND = {"hip": -0.458, "knee": -0.005, "ankle": 0.453,
             "neck": 0.349, "head": 0.349}
    CROUCH = {"hip": -1.15, "knee": -1.30, "ankle": -0.15,
              "neck": 0.349, "head": 0.349}
    T_LAND = 0.37  # expected time from start of tuck to touchdown

    # ---------- phase transitions ----------
    s = t - mem["t0"]
    ph = mem["phase"]

    if ph == "settle" and s >= 0.20:
        go("crouch")
    elif ph == "crouch" and s >= 0.34:
        go("lean")

    if mem["phase"] in ("crouch", "lean"):
        if rot + 0.03 * rate > 26.0:
            go("push")

    if mem["phase"] == "push":
        s = t - mem["t0"]
        airborne = s >= 0.07 and acc < 0.35
        if s >= 0.115 or airborne or (s >= 0.05 and rot > 78.0):
            go("tuck")
            mem["t_air"] = t

    if mem["phase"] == "tuck":
        since = t - mem["t_air"]
        remaining = max(0.0, T_LAND - since)
        # the spin slows to roughly 60% once the body is opened
        first = min(remaining, 0.05)
        pred = rot + rate * (first + 0.6 * (remaining - first))
        if (since > 0.08 and rot > 170.0 and pred >= 345.0) or remaining < 0.13:
            go("open")

    if mem["phase"] == "open":
        since = t - mem["t_air"]
        if (since > 0.24 and acc > 2.8) or since > 0.62:
            go("land")

    if mem["phase"] == "land" and t - mem["t0"] >= 0.035:
        go("balance")

    # ---------- outputs ----------
    ph = mem["phase"]
    s = t - mem["t0"]

    if ph == "settle":
        return dict(STAND)

    if ph == "crouch":
        a = clip(s / 0.22, 0.0, 1.0)
        a = a * a * (3.0 - 2.0 * a)
        return {k: STAND[k] + a * (CROUCH[k] - STAND[k]) for k in STAND}

    if ph == "lean":
        # plantarflex: tips the body backward over the heels
        out = dict(CROUCH)
        out["ankle"] = clip(CROUCH["ankle"] + 0.30 + 1.2 * s, -1.5, 1.5)
        out["neck"] = clip(0.349 + 1.5 * s, -1.5, 1.0)
        if s > 0.6:
            out["hip"] = clip(CROUCH["hip"] + 0.8 * (s - 0.6), -1.5, 0.3)
        return out

    if ph == "push":
        # drive the ground down and backward, throw the head back
        hip_t = 2.5 if obs["hip"] < 0.0 else 0.3
        knee_t = 1.2 if obs["knee"] < -0.25 else 0.1
        return {"hip": hip_t, "knee": knee_t, "ankle": 2.5,
                "neck": 1.8, "head": 1.5}

    if ph == "tuck":
        hip_t = -2.5 if obs["hip"] > -1.1 else -1.55
        knee_t = 2.5 if obs["knee"] < 1.1 else 1.55
        return {"hip": hip_t, "knee": knee_t, "ankle": 0.0,
                "neck": 1.05, "head": 1.5}

    if ph in ("open", "land"):
        if ph == "open":
            remaining = max(0.0, T_LAND - (t - mem["t_air"]))
            pred = rot + 0.7 * rate * remaining
            e = math.radians(clip(pred - 360.0, -55.0, 15.0))
            mem["e"] = e
        else:
            e = mem.get("e", 0.0)
        # legs placed under / slightly behind the body, sole parallel to the mat
        knee = -0.25
        hip = clip(-0.42 + e, -1.5, 0.2)
        ankle = clip(e - hip + knee, -1.2, 1.2)
        knee_t = knee
        if ph == "open" and obs["knee"] > 0.5:
            knee_t = -1.5  # overshoot to unfold faster
        return {"hip": hip, "knee": knee_t, "ankle": ankle,
                "neck": 0.349, "head": 0.349}

    return {"balance": True}
