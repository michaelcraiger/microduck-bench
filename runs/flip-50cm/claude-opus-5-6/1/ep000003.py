import math

D2R = math.pi / 180.0

# Leg geometry recovered from the fact table: the sole is flat when
# hip - knee + ankle = trunk lean (rad). The knee is already bent at 0, so
# POSITIVE knee crouches and NEGATIVE knee (towards -1) extends the leg.
# Version 0 had that backwards, and it also sagged forward while waiting.
STAND = {"hip": -0.458, "knee": -0.005, "ankle": 0.453, "neck": 0.349, "head": 0.349}
CROUCH = {"hip": -0.55, "knee": 0.65, "ankle": 1.35, "neck": 0.349, "head": 0.349}

D_CROUCH = 0.26      # crouch ramp, started at once so it cannot sag forward
PUSH_ROT = 28.0      # predicted backward lean (deg) that fires the push
PUSH_LEAD = 0.04     # servo delay compensation (s)
PUSH_MAX = 0.20      # longest push (s)
AIRTIME = 0.33       # expected flight time after lift-off (s)
OPEN_TIME = 0.15     # time needed to unfold the legs (s)


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def mix(a, b, s):
    s = clamp(s, 0.0, 1.0)
    return {k: a[k] + (b[k] - a[k]) * s for k in a}


def drive(target, measured, gain):
    # Overshoot the target in proportion to the remaining error.
    return clamp(target + gain * (target - measured), -2.5, 2.5)


def landing_pose(obs, tl):
    # Sole level with the mat at the predicted touchdown attitude,
    # feet slightly behind the com to absorb leftover backward spin.
    rot = obs["rotation_deg"]
    rate = obs["rate_dps"]
    pred = rot + 0.6 * rate * clamp(tl, 0.02, 0.15)
    err = clamp((pred - 360.0) * D2R, -0.8, 0.6)
    hip = clamp(-0.32 + err, -1.4, 0.5)
    knee = 0.15
    ankle = clamp(err - hip + knee, -1.4, 1.4)
    return {
        "hip": drive(hip, obs["hip"], 0.6),
        "knee": drive(knee, obs["knee"], 0.6),
        "ankle": drive(ankle, obs["ankle"], 0.3),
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

    # Safety net: tipped forward, so stand up again and retry
    if mem["phase"] == "recover":
        calm = abs(rot) < 8.0 and abs(rate) < 25.0
        if calm and t - mem["t_rec"] > 0.5 and t < 2.8:
            mem["phase"] = "prep"
            mem["t0"] = t
        else:
            return {"balance": True}

    # Crouch with the feet ahead of the com, then topple over the heels
    if mem["phase"] == "prep":
        dt = t - mem["t0"]
        if rot < -18.0:
            mem["phase"] = "recover"
            mem["t_rec"] = t
            return {"balance": True}
        if rot + PUSH_LEAD * rate > PUSH_ROT:
            mem["phase"] = "push"
            mem["t_push"] = t
        else:
            cmd = mix(STAND, CROUCH, dt / D_CROUCH)
            late = max(0.0, dt - D_CROUCH)
            # Lean harder and harder until the topple really starts
            cmd["ankle"] = min(2.0, cmd["ankle"] + 1.2 * late)
            cmd["hip"] = min(0.0, cmd["hip"] + 0.8 * max(0.0, late - 0.25))
            return cmd

    # Full leg extension: hip, knee and ankle all drive backward rotation
    if mem["phase"] == "push":
        dt = t - mem["t_push"]
        extended = obs["knee"] < -0.85 and obs["hip"] > 0.3
        light = dt >= 0.08 and acc < 0.5
        if light or (dt >= 0.06 and extended) or dt >= PUSH_MAX or rot > 95.0:
            mem["t_air"] = t
            mem["phase"] = "tuck"
        else:
            return {"hip": 2.5, "knee": -2.5, "ankle": 2.5,
                    "neck": 1.05, "head": 1.57}

    # Tuck B: the legs simply keep folding the way they already swing
    if mem["phase"] == "tuck":
        tl = AIRTIME - (t - mem["t_air"])
        final = rot + 0.03 * rate + 0.55 * rate * max(0.0, tl - 0.03)
        if (rot > 190.0 and final >= 355.0) or tl <= OPEN_TIME:
            mem["phase"] = "open"
            mem["t_open"] = t
        else:
            return {"hip": 2.4, "knee": -2.4, "ankle": 0.0,
                    "neck": 1.05, "head": 1.57}

    # Unfold and reach for the mat
    if mem["phase"] == "open":
        since_air = t - mem["t_air"]
        since_open = t - mem["t_open"]
        hit = acc > 3.0 and since_air > 0.20 and since_open > 0.05
        if hit or since_air > 0.48:
            mem["phase"] = "land"
        else:
            return landing_pose(obs, AIRTIME - since_air)

    # The learned policy catches and holds the landing
    return {"balance": True}
