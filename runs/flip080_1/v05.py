import math

# What the V4 runs showed:
#  - Attempt 1 (397 deg): the kick started one 20 ms step earlier than in the clean
#    traced V3 run (about 34 deg instead of 41). That gave more spin (1116 vs 956
#    dps near 100 deg) but less travel away from the platform (x -0.13 vs -0.16),
#    so the head hit the platform at 242 deg and the flip over-rotated.
#    With the threshold at 32 deg, the sampling decided which case occurred.
#  - Attempt 2 (371 deg): no early contact, just slightly too much rotation.
#    Clean landings so far were at 354-365 deg.
# Changes:
#  - kick at an effective 40 deg, with a partial command on the step before, so the
#    launch depends much less on the sampling instant
#  - ROT_GOAL back to 352: staying folded longer added unwanted rotation
#  - feet reach further back when clear over-rotation is expected

STAND = {"hip": -0.458, "knee": -0.005, "ankle": 0.453, "neck": 0.349, "head": 0.349}

DT = 0.02            # s, control period
ROT_KICK = 40.0      # deg, effective start of the hip drive
ROT_AIR = 55.0       # deg, treated as the start of the fall
ROT_TUCK = 82.0      # deg, fold the legs
T_FALL = 0.338       # s, from ROT_AIR to touchdown (measured)
OPEN_LAG = 0.055     # s, time at full spin rate after the opening command
OPEN_GAIN = 0.48     # fraction of the spin rate kept once open
ROT_OPEN = 332.0     # deg, predicted touchdown rotation that triggers opening
ROT_GOAL = 352.0     # deg, below this the legs stay partly folded
ROT_HEAD = 285.0     # deg, head has passed the wall, bring it back to neutral
FOOT_BACK = 0.50     # rad, legs reach behind the com to absorb backward speed
EST_BIAS = 9.0       # deg, optimism of the late estimate
EST_FULL = 366.0     # deg, estimates above this are left uncorrected


def _clip(x, lo, hi):
    return max(lo, min(hi, x))


def _landing_pose(rot, rate, t_rem, dt_open):
    # The spin rate keeps dropping while the body unfolds
    keep = _clip(0.54 + 2.8 * dt_open, 0.54, 0.95)
    r = _clip(rate, 0.0, 1300.0)
    est = rot + r * keep * max(t_rem, 0.0)

    # Leg aiming: correct the optimistic estimate, only when rotation is short
    aim = est
    if t_rem < 0.12:
        aim -= EST_BIAS * _clip((EST_FULL - est) / 10.0, 0.0, 1.0)

    e = _clip(math.radians(aim - 360.0), -0.40, 0.60)
    if t_rem > 0.12:
        # Swinging the legs forward early would cost trunk rotation
        e = max(e, -0.10)

    # Short of rotation: feet less far back. Too much: further back.
    if e < 0.0:
        back = FOOT_BACK + 0.8 * e
    else:
        back = FOOT_BACK + 0.5 * min(e, 0.50)
        # Clear over-rotation (above about 368 deg): reach back harder
        back += 0.8 * _clip(e - 0.14, 0.0, 0.30)

    # Short of rotation: stay partly folded to keep the spin rate up
    fold = 0.0
    if t_rem > 0.09:
        fold = _clip(0.02 * (ROT_GOAL - est), 0.0, 0.50)

    neck, head = STAND["neck"], STAND["head"]
    if rot < ROT_HEAD and t_rem > 0.08 and est < 385.0:
        neck, head = 0.90, 1.20

    return {
        "hip": STAND["hip"] + e + back + fold,
        "knee": -0.05 - 2.0 * fold,
        "ankle": STAND["ankle"] - back + fold,
        "neck": neck,
        "head": head,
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
            mem["pre_kick"] = False
        else:
            return {"balance": True}

    kick_part = 0.0
    if phase == "lean":
        dt = t - mem["t_lean"]
        falling_fwd = dt > 0.16 and rot < -13.0 and rate < 10.0
        stalled = dt > 1.10 and rot < 8.0 and rate < 40.0
        if (falling_fwd or stalled) and t < 2.6:
            mem["phase"] = "settle"
            mem["t_settle"] = t
            return {"balance": True}
        if rot >= ROT_KICK or mem.get("pre_kick", False):
            phase = "kick"
            mem["t_kick"] = t
        else:
            # Will the kick angle be crossed before the next sample?
            step = max(rate, 0.0) * DT
            if rot > 20.0 and rot + step > ROT_KICK:
                kick_part = _clip((rot + step - ROT_KICK) / max(step, 1.0), 0.0, 1.0)
                mem["pre_kick"] = True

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
        # Touchdown rotation if the body opens now
        pred = rot + rate * (OPEN_LAG + OPEN_GAIN * max(t_rem, 0.0))
        if (rot > 95.0 and pred > ROT_OPEN) or t_rem < 0.10:
            phase = "open"
            mem["t_open"] = t

    if phase == "open":
        hit = t_air > 0.30 and (acc > 2.6 or abs(d_rate) > 280.0)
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
        if kick_part > 0.0:
            # Fraction of a kick for the fraction of the step past the angle
            cmd["hip"] += 1.2 * kick_part
            cmd["ankle"] = 1.8 + 0.4 * kick_part
            cmd["head"] = 0.6 + 0.6 * kick_part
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
        return _landing_pose(rot, rate, t_rem, t - mem["t_open"])

    return {"balance": True}
