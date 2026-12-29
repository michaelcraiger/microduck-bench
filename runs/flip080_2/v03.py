import math


def act(obs, mem):
    # Version 2 took off well, but it tucked with the knees in FRONT (hip -1.6).
    # That swing cost time, and unfolding it (hip moving +) sped the trunk up, so it
    # landed at ~900 deg/s with folded legs and rolled on.
    # Now: same take-off, then tuck with the legs BEHIND (hip +, knee -), which
    # continues the push. Unfolding then swings the legs in the flip direction, which
    # slows the trunk, and the feet arrive behind the com, where they brake the spin.
    # Tuck depth and opening time come from an angular momentum estimate.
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
        mem["H"] = 0.057
        mem["prev"] = (t, hip, knee)

    def go(name):
        mem["phase"] = name
        mem["t0"] = t

    HIP_S, KNEE_S = -0.458, -0.005
    HIP_C, KNEE_C = 0.0, 0.60
    T_LAND = 0.29        # start of tuck to touchdown with extended legs
    T_OPEN = 0.15        # time needed to unfold
    ROT_LAND = 339.0     # desired rotation at touchdown
    FEET_BACK = 0.35     # leg angle behind vertical at touchdown
    KNEE_L = 0.12
    I_OPEN = 0.0046

    # ---------- joint speeds ----------
    pt, ph_, pk_ = mem["prev"]
    dt = t - pt
    if dt > 1e-4:
        hd = clip((hip - ph_) / dt, -18.0, 18.0)
        kd = clip((knee - pk_) / dt, -18.0, 18.0)
    else:
        hd = kd = 0.0
    mem["prev"] = (t, hip, knee)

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
            go("tuck")
            mem["t_air"] = t

    since = t - mem["t_air"]
    remaining = max(0.0, T_LAND - since)
    pred = 330.0
    if mem["phase"] in ("tuck", "open"):
        # inertia now, and momentum corrected for the moving legs
        fold = clip(abs(knee) / 1.5, 0.0, 1.0)
        inertia = I_OPEN - 0.0019 * fold
        h_now = inertia * math.radians(rate) - 0.0011 * hd + 0.0005 * kd
        h_now = clip(h_now, 0.040, 0.075)
        if since >= 0.035:
            mem["H"] += 0.4 * (h_now - mem["H"])
        # rotation at touchdown if the body starts to open right now
        first = min(remaining, 0.12)
        i_mid = 0.5 * (inertia + I_OPEN)
        spin = mem["H"] * (first / i_mid + (remaining - first) / I_OPEN)
        swing = (-0.0011 * (hip + 0.5) - 0.0005 * (KNEE_L - knee)
                 + 0.0010 * (neck - 0.349) + 0.0005 * (head - 0.349)) / 0.0039
        swing *= clip(remaining / 0.10, 0.0, 1.0)
        pred = rot + math.degrees(spin + swing)

    if mem["phase"] == "tuck":
        if (since >= 0.055 and rot > 165.0 and pred >= ROT_LAND) \
                or remaining <= T_OPEN:
            go("open")

    if mem["phase"] == "open":
        if (since > 0.20 and acc > 3.0) or since > 0.45:
            go("land")

    if mem["phase"] == "land" and t - mem["t0"] >= 0.035:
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
        return {"hip": 0.8, "knee": -2.5, "ankle": 2.5,
                "neck": 1.4, "head": 2.0}

    if ph == "tuck":
        # fold the legs behind the body, only as deep as the rotation requires
        if since < 0.035:
            d = 0.5
        else:
            d = clip((ROT_LAND - pred) / 30.0, 0.0, 1.0)
        return {"hip": 0.35 + 0.90 * d,
                "knee": -0.50 - 1.20 * d,
                "ankle": 0.2,
                "neck": 1.0, "head": 1.2}

    if ph in ("open", "land"):
        if ph == "open":
            mem["e"] = math.radians(clip(pred - 360.0, -50.0, 20.0))
        e = mem.get("e", -0.35)
        # feet behind the com at touchdown, sole parallel to the mat
        hip_goal = clip(HIP_S + e + FEET_BACK, -1.3, 0.35)
        ankle_goal = clip(e - hip_goal + KNEE_L, -1.2, 1.2)
        hip_t, knee_t = hip_goal, KNEE_L
        if ph == "open":
            # overshoot the targets to unfold faster
            if hip > hip_goal + 0.35:
                hip_t = hip_goal - 1.0
            if knee < KNEE_L - 0.35:
                knee_t = KNEE_L + 1.0
        else:
            # load the heels: this brakes the backward rotation
            ankle_goal -= 0.2
        return {"hip": hip_t, "knee": knee_t, "ankle": ankle_goal,
                "neck": 0.349, "head": 0.349}

    # "recover" and "balance"
    return {"balance": True}
