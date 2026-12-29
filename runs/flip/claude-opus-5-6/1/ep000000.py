import math

STAND = {"hip": -0.458, "knee": -0.005, "ankle": 0.453, "neck": 0.349, "head": 0.349}

T_SETTLE = 0.40      # quiet stand before starting
ROT_KICK = 32.0      # deg, start of the hip drive
ROT_AIR = 55.0       # deg, treated as the start of the fall
ROT_TUCK = 82.0      # deg, fold the legs
T_FALL = 0.36        # s, from ROT_AIR to touchdown
ROT_LAND = 352.0     # deg, desired rotation at touchdown


def _clip(x, lo, hi):
    return max(lo, min(hi, x))


def _landing_pose(rot, rate, t_rem):
    # Legs point at the ground, slightly behind the com to absorb backward speed
    look = _clip(t_rem, 0.0, 0.04)
    e = math.radians(rot + rate * look - 360.0)
    e = _clip(e, -0.75, 0.55)
    bias = 0.18
    return {
        "hip": STAND["hip"] + e + bias,
        "knee": -0.05,
        "ankle": STAND["ankle"] - bias - 0.05,
        "neck": STAND["neck"],
        "head": STAND["head"],
    }


def act(obs, mem):
    t = obs["time_s"]
    rot = obs["rotation_deg"]
    rate = obs["rate_dps"]
    acc = obs["accel_g"]

    phase = mem.get("phase", "settle")

    if phase == "settle":
        if t < T_SETTLE:
            return dict(STAND)
        phase = "lean"
        mem["t_lean"] = t

    # Record the approximate start of the fall
    if "t_air" not in mem and phase in ("lean", "kick") and rot > ROT_AIR:
        mem["t_air"] = t

    if phase == "lean" and rot > ROT_KICK:
        phase = "kick"
        mem["t_kick"] = t

    if phase == "kick":
        if rot > ROT_TUCK or (t - mem["t_kick"] > 0.22 and rot > ROT_AIR):
            phase = "tuck"
            if "t_air" not in mem:
                mem["t_air"] = t

    t_air = t - mem["t_air"] if "t_air" in mem else 0.0
    t_rem = T_FALL - t_air

    if phase == "tuck":
        # Opening the body roughly halves the spin rate
        pred = rot + 0.55 * rate * max(t_rem, 0.0)
        if (rot > 200.0 and pred > ROT_LAND) or t_rem < 0.11:
            phase = "open"
            mem["t_open"] = t

    if phase == "open":
        hit = acc > 3.0 and t_air > 0.24 and t - mem["t_open"] > 0.03
        if hit or t_air > 0.58:
            phase = "land"
            mem["t_land"] = t

    mem["phase"] = phase

    if phase == "lean":
        dt = t - mem["t_lean"]
        # Drive the ankles toe-down and throw the head back to topple
        cmd = {
            "hip": -0.40,
            "knee": 0.0,
            "ankle": 1.25,
            "neck": 1.0,
            "head": 0.6,
        }
        if dt > 0.35:
            # Not toppling yet: push harder
            cmd["ankle"] = 1.8
            cmd["hip"] = -0.40 + min(0.6, 1.5 * (dt - 0.35))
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
