import math


def act(obs, mem):
    # Version 4 landed on the feet but under-rotated (298-325 deg): opening right at
    # take-off dropped the spin from ~1090 to ~620 deg/s, and the assumed minimum of
    # 750 deg/s hid the shortfall. The hip then ran to -1.1, which cost more rotation
    # and put the feet ~6 cm behind the com, so touchdown threw the robot on its face.
    # Now:
    #  - same take-off, then a short tuck with the legs BEHIND and the head back,
    #    held until the predicted touchdown rotation reaches ~342 deg
    #  - spin estimate corrected for tuck inertia, with realistic limits
    #  - feet ~2.7 cm behind the com, which should cancel ~700 deg/s at touchdown
    #  - knees driven harder against collapse on landing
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
        mem["w"] = 740.0
        mem["hip_goal"] = -0.50
        mem["prev"] = (t, hip, knee, ank)

    def go(name):
        mem["phase"] = name
        mem["t0"] = t

    HIP_S, KNEE_S, ANK_S = -0.458, -0.005, 0.453
    HIP_C, KNEE_C = 0.0, 0.60
    T_LAND = 0.29       # end of push to touchdown with extended legs
    T_OPEN = 0.14       # time needed to unfold
    ROT_LAND = 342.0    # desired rotation at touchdown
    D_FEET = 0.027      # feet behind the com at touchdown (m)
    KNEE_L = 0.12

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

    # ---------- transitions up to take-off ----------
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
            go("tuck")
            mem["t_air"] = t

    since = t - mem["t_air"]
    remaining = max(0.0, T_LAND - since)
    e = -0.31

    # ---------- flight prediction ----------
    if mem["phase"] in ("tuck", "open"):
        # spin with the reaction of the moving legs removed, converted to the
        # spin the body will have once it is open
        fold = clip((KNEE_L - knee) / 1.3, 0.0, 1.0)
        w_now = rate - math.degrees(0.30 * hd - 0.10 * kd)
        w_open = clip(w_now * (1.0 - 0.28 * fold), 620.0, 900.0)
        if since >= 0.03:
            mem["w"] += 0.35 * (w_open - mem["w"])
        w = mem["w"]

        # rotation at touchdown if the body opens from now on
        extra = 0.5 * 0.36 * fold * w * min(remaining, 0.10)
        swing = 0.30 * (mem["hip_goal"] - hip) - 0.10 * (KNEE_L - knee)
        swing = math.degrees(swing) * clip(remaining / 0.08, 0.0, 1.0)
        pred = rot + w * remaining + extra + swing

        if mem["phase"] == "tuck":
            if (since >= 0.05 and rot > 160.0 and pred >= ROT_LAND) \
                    or remaining <= T_OPEN:
                go("open")

        # hip angle that places the feet D_FEET behind the com
        if mem["phase"] == "open":
            e = math.radians(clip(pred - 360.0, -45.0, 25.0))
            shift = 0.023 * (neck - 0.349) - 0.011 * (head - 0.349)
            shift *= 0.5       # the head is on its way forward
            arg = (D_FEET + 0.004 + 0.041 * math.sin(e)
                   + 0.05 * KNEE_L + shift) / 0.0925
            goal = -0.435 + e + math.asin(clip(arg, -0.8, 0.8))
            goal = clip(goal, -0.90, 0.30)
            mem["hip_goal"] += 0.5 * (goal - mem["hip_goal"])

    if mem["phase"] == "open":
        if (since > 0.20 and rot > 285.0 and acc > 3.5) or since > 0.36:
            go("land")

    if mem["phase"] == "land":
        s = t - mem["t0"]
        if (s >= 0.06 and abs(rate) < 140.0) or s > 0.26:
            go("balance")

    # ---------- outputs ----------
    ph = mem["phase"]
    s = t - mem["t0"]

    # stiffer and damped tracking of the weak servos
    def drive(g, q, qd, cap):
        return clip(g + clip(0.8 * (g - q), -cap, cap) - 0.02 * qd, -2.5, 2.5)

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

    if ph == "tuck":
        # legs folded behind the body: continues the push motion
        return {"hip": drive(0.32, hip, hd, 0.5),
                "knee": drive(-1.15, knee, kd, 0.6),
                "ankle": 0.25,
                "neck": 1.05, "head": 1.55}

    if ph == "open":
        hip_goal = mem["hip_goal"]
        # sole parallel to the mat at touchdown
        ankle_goal = clip(e - hip_goal + KNEE_L, -1.0, 1.0)

        # head stays folded back until it has cleared the platform face
        if rot > 298.0:
            neck_t, head_t = 0.30, 0.30
        else:
            neck_t, head_t = 1.05, 1.55

        return {"hip": drive(hip_goal, hip, hd, 1.0),
                "knee": drive(KNEE_L, knee, kd, 1.1),
                "ankle": drive(ankle_goal, ank, ad, 0.8),
                "neck": neck_t, "head": head_t}

    if ph == "land":
        # bring the trunk upright and remove the remaining spin
        e_now = math.radians(clip(rot - 360.0, -60.0, 60.0))
        corr = -(0.8 * (e_now + 0.05) + 0.06 * math.radians(rate))
        corr = clip(corr, -1.1, 0.5)
        # push back against the knees folding under the impact
        knee_t = 0.08 - clip(1.2 * (knee - 0.08), -0.3, 0.8)
        return {"hip": HIP_S + corr,
                "knee": knee_t,
                "ankle": ANK_S + 0.08 + 0.7 * corr,
                "neck": 0.25, "head": 0.349}

    # "recover" and "balance"
    return {"balance": True}
