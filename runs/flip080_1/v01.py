import math

STAND = {"hip": -0.458, "knee": -0.005, "ankle": 0.453, "neck": 0.349, "head": 0.349}

ROT_KICK = 32.0      # deg, start of the hip drive
ROT_AIR = 55.0       # deg, treated as the start of the fall
ROT_TUCK = 82.0      # deg, fold the legs
T_FALL = 0.338       # s, from ROT_AIR to touchdown (measured)
ROT_LAND = 340.0     # deg, slightly short: the leftover spin finishes the turn
FOOT_BACK = 0.50     # rad, legs reach behind the com to absorb backward speed


def _clip(x, lo, hi):
    return max(lo, min(hi, x))


def _landing_pose(rot, rate, t_rem):
    # Aim the legs for the rotation expected at touchdown, sole parallel to mat
    r = _clip(rate, 0.0, 800.0)
    pred = rot + r * max(t_rem, 0.0)
    e = _clip(math.radians(pred - 360.0), -0.60, 0.60)
    return {
        "hip": STAND["hip"] + e + FOOT_BACK,
        "knee": -0.05,
        "ankle": STAND["ankle"] - FOOT_BACK,
        "neck": STAND["neck"],
        "head": STAND["head"],
    }


def act(obs, mem):
    t = obs["time_s"]
    rot = obs["rotation_deg"]
    rate = obs["rate_dps"]
    acc = obs["accel_g"]

    if "phase" not in mem:
        mem["phase"] = "settle"
        mem["t_settle"] = t
        mem["tries"] = 0
        mem["prev_rate"] = rate
    phase = mem["phase"]
    d_rate = rate - mem["prev_rate"]
    mem["prev_rate"] = rate

    # The fixed stand pose slowly falls forward, so settle with feedback
    if phase == "settle":
        ds = t - mem["t_settle"]
        ready = ds >= 0.30 and -4.0 < rot < 12.0 and abs(rate) < 25.0
        if ready or (ds > 0.90 and rot > -9.0) or ds > 1.5:
            phase = "lean"
            mem["t_lean"] = t
            mem["tries"] += 1
        else:
            return {"balance": True}

    if phase == "lean":
        dt = t - mem["t_lean"]
        falling_fwd = dt > 0.16 and rot < -13.0 and rate < 10.0
        stalled = dt > 1.10 and rot < 8.0 and rate < 40.0
        if (falling_fwd or stalled) and t < 2.6:
            mem["phase"] = "settle"
            mem["t_settle"] = t
            return {"balance": True}
        if rot > ROT_KICK:
            phase = "kick"
            mem["t_kick"] = t

    # Start of the fall, interpolated between samples
    if "t_air" not in mem and phase == "kick" and rot > ROT_AIR:
        mem["t_air"] = t - _clip((rot - ROT_AIR) / max(rate, 200.0), 0.0, 0.02)

    if phase == "kick":
        if rot > ROT_TUCK or (t - mem["t_kick"] > 0.22 and rot > ROT_AIR):
            phase = "tuck"
            if "t_air" not in mem:
                mem["t_air"] = t

    t_air = t - mem["t_air"] if "t_air" in mem else 0.0
    t_rem = T_FALL - t_air

    if phase == "tuck":
        # Rotation still to come if the body opens now: a short lag at the
        # full rate, then about half of it
        pred = rot + rate * (0.035 + 0.48 * max(t_rem, 0.0))
        if (rot > 115.0 and pred > ROT_LAND) or t_rem < 0.10:
            phase = "open"
            mem["t_open"] = t

    if phase == "open":
        hit = t_air > 0.27 and (acc > 2.6 or abs(d_rate) > 280.0)
        if hit or t_air > 0.42:
            phase = "land"
            mem["t_land"] = t

    mem["phase"] = phase

    if phase == "lean":
        dt = t - mem["t_lean"]
        extra = 0.12 * (mem["tries"] - 1)
        # Drive the toes down and throw the head back to topple
        cmd = {
            "hip": -0.40 + extra,
            "knee": 0.0,
            "ankle": 1.25 + 2.0 * extra,
            "neck": 1.0,
            "head": 0.6,
        }
        if dt > 0.35 or rot > 6.0:
            cmd["ankle"] = 1.8
            cmd["hip"] += _clip(1.5 * (dt - 0.35), 0.0, 0.6)
        return cmd

    if phase == "kick":
        # Legs sweep back against the edge, spinning the trunk backward
        return {
            "hip": 2.5,
            "knee": 0.0,
            "ankle": 2.2,
            "neck": 1.05,
            "head": 1.2,
        }

    if phase == "tuck":
        return {
            "hip": 2.3,
            "knee": -2.3,
            "ankle": 0.0,
            "neck": 1.05,
            "head": 1.57,
        }

    if phase == "open":
        return _landing_pose(rot, rate, t_rem)

    return {"balance": True}
