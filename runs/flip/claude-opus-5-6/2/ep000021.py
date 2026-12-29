import math


def act(obs, mem):
    # What the numbers say:
    #  - V4 is the only version that succeeded (3 of 3). It opened at take-off and
    #    touched down at 305-325 deg, but the feet were too far behind the com, so it
    #    pitched forward and its head touched the mat before it recovered.
    #  - V5 and V6 held the spin longer. They clipped the platform with the head or
    #    feet, landed at up to 399 deg with ~500-1050 deg/s left, and rolled on over
    #    the back. Too much rotation is fatal, a little too little is recoverable.
    # So this is V4's take-off and flight, with two small corrections:
    #  - hip limit -0.95 instead of -1.1: the late forward leg swing costs less
    #    rotation (~3 deg) and the feet land ~1 cm less far behind the com
    #  - after an under-rotated touchdown the head is held further back, away from
    #    the mat, instead of being driven down towards it
    t = obs["time_s"]
    rot = obs["rotation_deg"]
    rate = obs["rate_dps"]
    acc = obs["accel_g"]
    hip = obs["hip"]
    knee = obs["knee"]
    ank = obs["ankle"]
    neck = obs["neck"]
    head = obs["head"]

    def clip(x, lo, hi):
        return max(lo, min(hi, x))

    if "phase" not in mem:
        mem["phase"] = "lean"
        mem["t0"] = t
        mem["t_air"] = t
        mem["c"] = 0.0
        mem["w"] = 920.0
        mem["hip_goal"] = -0.35
        mem["prev"] = (t, hip, knee, ank)

    def go(name):
        mem["phase"] = name
        mem["t0"] = t

    HIP_S, KNEE_S, ANK_S = -0.458, -0.005, 0.453
    HIP_C, KNEE_C = 0.0, 0.60
    T_LAND = 0.29       # end of push to touchdown with extended legs
    D_FEET = 0.028      # feet behind the com at touchdown (m)
    KNEE_L = 0.15
    HIP_MIN = -0.95     # limit of the forward leg swing in flight

    # ---------- joint speeds ----------
    pt, p_hip, p_knee, p_ank = mem["prev"]
    dt = t - pt
    if dt > 1e-4:
        hd = clip((hip - p_hip) / dt, -18.0, 18.0)
        kd = clip((knee - p_knee) / dt, -18.0, 18.0)
        ad = clip((ank - p_ank) / dt, -18.0, 18.0)
    else:
        hd = kd = ad = 0.0
    mem["prev"] = (t, hip, knee, ank)

    # ---------- phase transitions ----------
    if mem["phase"] == "recover":
        s = t - mem["t0"]
        if s > 0.5 and -8.0 < rot < 12.0 and abs(rate) < 40.0 and t < 2.8:
            mem["c"] = 0.0
            go("lean")

    if mem["phase"] == "lean":
        if rot < -20.0:
            go("recover")
        elif rot > 12.0 and rot + 0.04 * rate > 32.0:
            go("push")

    if mem["phase"] == "push":
        s = t - mem["t0"]
        airborne = s >= 0.08 and acc < 0.35
        extended = s >= 0.06 and knee < -0.60
        if s >= 0.14 or airborne or extended or (s >= 0.05 and rot > 80.0):
            go("air")
            mem["t_air"] = t

    since = t - mem["t_air"]

    if mem["phase"] == "air":
        if (since > 0.20 and rot > 295.0 and acc > 3.5) or since > 0.34:
            go("land")

    if mem["phase"] == "land":
        s = t - mem["t0"]
        if (s >= 0.06 and abs(rate) < 130.0) or s > 0.30:
            go("balance")

    # ---------- outputs ----------
    ph = mem["phase"]
    s = t - mem["t0"]

    if ph == "lean":
        # crouch progress, only while the body is upright and moving backward
        if rot > -4.0 and rate > 0.0:
            mem["c"] = min(1.0, mem["c"] + 0.08)
        c = mem["c"]
        late = clip(s - 0.6, 0.0, 1.0)

        # heel lift angle: > 0 means standing on the toes
        lift = hip - knee + ank - math.radians(rot)
        lead = 0.32 + 0.25 * late - 2.0 * lift
        if 0.0 < c < 1.0:
            lead += 0.25
        if rot > 10.0:
            lead += 0.25
        lead = clip(lead, 0.05, 0.9)

        # head goes back smoothly: shifts the com backward
        b = clip((s + 0.02) / 0.32, 0.0, 1.0)
        b = b * b * (3.0 - 2.0 * b)
        return {"hip": HIP_S + c * (HIP_C - HIP_S) + 0.4 * late,
                "knee": KNEE_S + c * (KNEE_C - KNEE_S),
                "ankle": clip(ank + lead, -0.6, 2.3),
                "neck": 0.349 + b * 0.68,
                "head": 0.349}

    if ph == "push":
        return {"hip": 0.5, "knee": -2.5, "ankle": 2.5,
                "neck": 1.4, "head": 2.0}

    if ph == "air":
        remaining = max(0.0, T_LAND - since)

        # spin rate with the reaction of the moving legs removed
        if since >= 0.03:
            w_now = rate - math.degrees(0.30 * hd - 0.10 * kd)
            mem["w"] += 0.3 * (clip(w_now, 750.0, 1080.0) - mem["w"])

        # rotation at touchdown, including the leg swing still to come
        swing = 0.30 * (mem["hip_goal"] - hip) - 0.10 * (KNEE_L - knee)
        swing = math.degrees(swing) * clip(remaining / 0.08, 0.0, 1.0)
        pred = rot + mem["w"] * remaining + swing
        e = math.radians(clip(pred - 360.0, -45.0, 25.0))

        # fold the knees a little only when the rotation would be too small
        fold = 0.0
        if remaining > 0.13 and since > 0.03:
            fold = clip((328.0 - pred) / 40.0, 0.0, 1.0)
        knee_goal = KNEE_L - 1.2 * fold

        # hip angle that places the feet D_FEET behind the com
        shift = 0.023 * (neck - 0.349) - 0.011 * (head - 0.349)
        shift *= 0.5           # the head is on its way forward
        arg = (D_FEET + 0.004 + 0.041 * math.sin(e)
               + 0.05 * KNEE_L + shift) / 0.0925
        goal = -0.435 + e + math.asin(clip(arg, -0.8, 0.8))
        goal = clip(goal, HIP_MIN, 0.30)
        mem["hip_goal"] += 0.5 * (goal - mem["hip_goal"])
        hip_goal = mem["hip_goal"]

        # sole parallel to the mat at touchdown
        ankle_goal = clip(e - hip_goal + KNEE_L, -1.0, 1.0)

        # stiffer and damped tracking of the weak servos
        def drive(g, q, qd):
            return clip(g + clip(0.8 * (g - q), -0.8, 0.8) - 0.02 * qd,
                        -2.5, 2.5)

        # head stays folded back until it has cleared the platform face
        if rot > 288.0:
            neck_t, head_t = 0.30, 0.30
        else:
            neck_t, head_t = 1.05, 1.55

        return {"hip": drive(hip_goal, hip, hd),
                "knee": drive(knee_goal, knee, kd),
                "ankle": drive(ankle_goal, ank, ad),
                "neck": neck_t, "head": head_t}

    if ph == "land":
        # hip and ankle bring the trunk upright and remove the remaining spin
        e_now = math.radians(clip(rot - 360.0, -60.0, 60.0))
        corr = -(0.8 * (e_now + 0.05) + 0.06 * math.radians(rate))
        corr = clip(corr, -1.1, 0.5)
        # still pitched forward: keep the head up and away from the mat
        neck_t = 0.60 if rot < 335.0 else 0.25
        return {"hip": HIP_S + corr,
                "knee": 0.10,
                "ankle": ANK_S + 0.10 + 0.7 * corr,
                "neck": neck_t, "head": 0.349}

    # "recover" and "balance"
    return {"balance": True}
