import math


def act(obs, mem):
    # Leg geometry worked out from the robot facts:
    #   with the sole flat, body pitch = hip - knee + ankle  (radians)
    #   the leg is LONGEST near hip -1.0, knee -1.0, so the old "crouch" was
    #   really a leg extension, and nothing stopped the forward topple.
    #   A true crouch has hip > -0.46 and knee > 0.
    t = obs["time_s"]
    rot = obs["rotation_deg"]
    rate = obs["rate_dps"]
    acc = obs["accel_g"]
    hip = obs["hip"]
    knee = obs["knee"]

    def clip(x, lo, hi):
        return max(lo, min(hi, x))

    if "phase" not in mem:
        mem["phase"] = "crouch"
        mem["t0"] = t
        mem["t_air"] = t

    def go(name):
        mem["phase"] = name
        mem["t0"] = t

    HIP_S, KNEE_S = -0.458, -0.005
    HIP_C, KNEE_C = 0.15, 1.00
    T_LAND = 0.39      # expected time from start of tuck to touchdown
    ROT_LAND = 343.0   # desired rotation at touchdown

    # ---------- phase transitions ----------
    if mem["phase"] == "crouch" and t - mem["t0"] >= 0.50:
        go("lean")

    if mem["phase"] == "lean":
        if rot + 0.03 * rate > 24.0:
            go("push")

    if mem["phase"] == "push":
        s = t - mem["t0"]
        airborne = s >= 0.06 and acc < 0.35
        extended = s >= 0.06 and knee < 0.05
        if s >= 0.135 or airborne or extended or (s >= 0.05 and rot > 75.0):
            go("tuck")
            mem["t_air"] = t

    if mem["phase"] == "tuck":
        since = t - mem["t_air"]
        remaining = max(0.0, T_LAND - since)
        # the spin slows to roughly 60% once the body has opened
        first = min(remaining, 0.06)
        pred = rot + rate * (first + 0.6 * (remaining - first))
        if (since > 0.10 and rot > 170.0 and pred >= ROT_LAND) \
                or remaining < 0.13:
            go("open")

    if mem["phase"] == "open":
        since = t - mem["t_air"]
        if (since > 0.27 and acc > 3.0) or since > 0.62:
            go("land")

    if mem["phase"] == "land" and t - mem["t0"] >= 0.035:
        go("balance")

    # ---------- outputs ----------
    ph = mem["phase"]
    s = t - mem["t0"]

    if ph == "crouch":
        a = clip(s / 0.32, 0.0, 1.0)
        a = a * a * (3.0 - 2.0 * a)
        # hold the trunk near upright through the ankle, from measured angles
        des = math.radians(-3.0 + 3.0 * a)
        err = des - math.radians(rot)
        ankle = knee - hip + des + 0.7 * err - 0.04 * math.radians(rate)
        return {"hip": HIP_S + a * (HIP_C - HIP_S),
                "knee": KNEE_S + a * (KNEE_C - KNEE_S),
                "ankle": clip(ankle, -0.6, 1.8),
                "neck": 0.349, "head": 0.349}

    if ph == "lean":
        # plantarflex to tip the body backward over the heels, never braking
        des_deg = max(60.0 * s, rot + 5.0)
        des = math.radians(min(des_deg, 50.0))
        err = des - math.radians(rot)
        ankle = knee - hip + des + 0.7 * err
        return {"hip": HIP_C, "knee": KNEE_C,
                "ankle": clip(ankle, -0.6, 2.2),
                "neck": clip(0.349 + 1.5 * s, 0.349, 0.8),
                "head": 0.349}

    if ph == "push":
        # the knee drives the stroke; the hip yields only a little so that the
        # push turns the trunk backward; the head is thrown back
        return {"hip": -0.15, "knee": -2.5, "ankle": 2.5,
                "neck": 1.8, "head": 1.8}

    if ph == "tuck":
        return {"hip": -2.5 if hip > -1.25 else -1.55,
                "knee": 2.5 if knee < 1.2 else 1.55,
                "ankle": 0.0,
                "neck": 1.5 if obs["neck"] < 0.8 else 1.05,
                "head": 2.2 if obs["head"] < 1.2 else 1.55}

    if ph in ("open", "land"):
        if ph == "open":
            remaining = max(0.0, T_LAND - (t - mem["t_air"]))
            pred = rot + 0.7 * rate * remaining
            mem["e"] = math.radians(clip(pred - 360.0, -55.0, 15.0))
        e = mem.get("e", -0.3)
        # feet somewhat behind the com to stop the backward spin and travel,
        # sole parallel to the mat
        knee_goal = 0.10
        hip_goal = clip(HIP_S + e + 0.30, -1.5, 0.25)
        ankle_goal = clip(e - hip_goal + knee_goal, -1.2, 1.2)
        hip_t, knee_t = hip_goal, knee_goal
        if ph == "open":
            # overshoot the targets to unfold faster
            if knee > knee_goal + 0.5:
                knee_t = -1.5
            if hip < hip_goal - 0.5:
                hip_t = hip_goal + 0.8
        return {"hip": hip_t, "knee": knee_t, "ankle": ankle_goal,
                "neck": 0.349, "head": 0.349}

    return {"balance": True}
