import math

D2R = math.pi / 180.0

STAND = {"hip": -0.458, "knee": -0.005, "ankle": 0.453, "neck": 0.349, "head": 0.349}
CROUCH = {"hip": -1.0, "knee": -0.9, "ankle": 0.10, "neck": 0.20, "head": 0.349}

T_CROUCH = 0.20      # start of crouch
D_CROUCH = 0.30      # crouch ramp duration
T_LEAN = 0.70        # start of the backward lean
PUSH_ROT = 35.0      # predicted trunk rotation that fires the push
AIRTIME = 0.29       # expected flight time after lift-off


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def mix(a, b, s):
    s = clamp(s, 0.0, 1.0)
    return {k: a[k] + (b[k] - a[k]) * s for k in a}


def landing_pose(rot, rate, tl):
    # Keep the sole level with the mat at the predicted touchdown attitude,
    # feet slightly behind the com to absorb leftover backward spin.
    pred = rot + 0.6 * rate * clamp(tl, 0.0, 0.12)
    err = clamp((pred - 360.0) * D2R, -0.8, 0.6)
    bias = 0.15
    return {
        "hip": clamp(-0.458 + err + bias, -1.5, 0.6),
        "knee": -0.10,
        "ankle": clamp(0.453 - bias - 0.10, -1.5, 1.5),
        "neck": 0.349,
        "head": 0.349,
    }


def act(obs, mem):
    t = obs["time_s"]
    rot = obs["rotation_deg"]
    rate = obs["rate_dps"]
    acc = obs["accel_g"]

    if "phase" not in mem:
        mem["phase"] = "prep"
        mem["t0"] = t
    t = t - mem["t0"]

    # settle, crouch, then lean back using the ankles
    if mem["phase"] == "prep":
        if t < T_CROUCH:
            return dict(STAND)
        cmd = mix(STAND, CROUCH, (t - T_CROUCH) / D_CROUCH)
        if t >= T_LEAN:
            cmd["ankle"] = min(1.5, CROUCH["ankle"] + 2.2 * (t - T_LEAN))
        if rot + 0.03 * rate > PUSH_ROT:
            mem["phase"] = "push"
            mem["t_push"] = t
        else:
            return cmd

    # explosive hip / knee / ankle extension with head throw
    if mem["phase"] == "push":
        dt = t - mem["t_push"]
        if dt >= 0.06 and "t_air" not in mem and acc < 0.6:
            mem["t_air"] = t
        airborne = "t_air" in mem
        if (airborne and dt >= 0.08) or dt >= 0.16 or rot > 85.0:
            if not airborne:
                mem["t_air"] = t
            mem["phase"] = "tuck"
        else:
            return {"hip": 2.5, "knee": 0.6, "ankle": 2.5,
                    "neck": 2.0, "head": 2.0}

    # tuck B: the hips keep moving the way they were already swinging
    if mem["phase"] == "tuck":
        tl = AIRTIME - (t - mem["t_air"])
        final = rot + 0.03 * rate + 0.62 * rate * max(0.0, tl - 0.03)
        if (rot > 200.0 and final >= 352.0) or tl <= 0.11:
            mem["phase"] = "open"
            mem["t_open"] = t
        else:
            return {"hip": 2.3, "knee": -2.4, "ankle": 0.0,
                    "neck": 1.05, "head": 1.57}

    # unfold and reach for the mat
    if mem["phase"] == "open":
        since_air = t - mem["t_air"]
        since_open = t - mem["t_open"]
        hit = acc > 2.5 and since_air > 0.20 and since_open > 0.05
        if hit or since_air > 0.50:
            mem["phase"] = "land"
        else:
            return landing_pose(rot, rate, AIRTIME - since_air)

    # the learned policy catches and holds the landing
    return {"balance": True}
