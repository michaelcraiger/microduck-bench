import math

D2R = math.pi / 180.0

# What the version 2 trace showed:
#  * The trunk was only 7-15 cm behind its start while it spun at up to 1600 dps,
#    so the foot hit the platform again near 144 deg and the head struck the edge
#    near 267 deg. It needs more backward travel, not more spin.
#  * The lean used up the whole ankle range (1.58 before the push), so the ankle
#    could not push. A shallower crouch and a capped lean keep some in reserve.
#  * Hip extension sweeps the feet backward: it brakes the travel, then swings the
#    feet down onto the platform. It now starts later and is limited until the
#    body is well past horizontal.
#  * Touchdown came about 0.28 s after 55 deg, with the hip still 0.7 rad short of
#    its landing angle. The clock is shorter and the hip folds less.
# Sole is flat when hip - knee + ankle = trunk lean (rad); positive knee crouches.
STAND = {"hip": -0.458, "knee": -0.005, "ankle": 0.453, "neck": 0.349, "head": 0.349}
CROUCH = {"hip": -0.55, "knee": 0.20, "ankle": 0.92, "neck": 0.349, "head": 0.349}

T_SETTLE = 0.50      # minimum time on the balance policy before the crouch (s)
D_CROUCH = 0.24      # crouch ramp (s)
ANKLE_CAP = 1.42     # lean limit that keeps ankle travel for the push (rad)
T_FORCE = 0.80       # after this long, lean with the full ankle range (s)
PUSH_ROT = 38.0      # predicted backward lean (deg) that fires the push
PUSH_LEAD = 0.04     # servo delay compensation (s)
HIP_DELAY = 0.05     # legs extend first, then the hips add spin (s)
PUSH_MAX = 0.18      # longest push (s)
ROT_LEAVE = 85.0     # past this rotation the feet must get out of the way (deg)
ROT_FOLD = 130.0     # past this rotation the hips may fold fully (deg)
ROT_MARK = 55.0      # the flight clock starts at this rotation (deg)
FALL_TIME = 0.29     # from ROT_MARK to touchdown (s)
OPEN_TIME = 0.15     # time needed to unfold the legs (s)
HEAD_TIME = 0.08     # head stays tucked until this long before touchdown (s)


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
    cmd = {
        "hip": drive(hip, obs["hip"], 0.8),
        "knee": drive(knee, obs["knee"], 0.7),
        "ankle": drive(ankle, obs["ankle"], 0.4),
    }
    if tl > HEAD_TIME:
        # Keep the head folded while it swings past the platform
        cmd["neck"] = 1.05
        cmd["head"] = 1.57
    else:
        cmd["neck"] = 0.349
        cmd["head"] = 0.349
    return cmd


def act(obs, mem):
    t = obs["time_s"]
    rot = obs["rotation_deg"]
    rate = obs["rate_dps"]
    acc = obs["accel_g"]

    if "phase" not in mem:
        mem["phase"] = "settle"
        mem["t_set"] = t

    # The learned policy gives a repeatable, upright start (also after a retry)
    if mem["phase"] == "settle":
        waited = t - mem["t_set"]
        calm = abs(rot) < 5.0 and abs(rate) < 25.0
        steady = abs(rot) < 12.0 and abs(rate) < 60.0
        if (waited >= T_SETTLE and calm) or (waited >= 1.2 and steady):
            mem["phase"] = "prep"
            mem["t0"] = t
        else:
            return {"balance": True}

    # Very shallow crouch, then topple backward over the heels
    if mem["phase"] == "prep":
        dt = t - mem["t0"]
        if rot < -22.0 and t < 2.6:
            mem["phase"] = "settle"
            mem["t_set"] = t
            return {"balance": True}
        if rot + PUSH_LEAD * rate > PUSH_ROT:
            mem["phase"] = "push"
            mem["t_push"] = t
        else:
            cmd = mix(STAND, CROUCH, dt / D_CROUCH)
            late = max(0.0, dt - D_CROUCH)
            # Lean harder until it topples, but save ankle travel for the push
            cap = ANKLE_CAP
            if late > T_FORCE:
                cap = min(2.2, ANKLE_CAP + 2.0 * (late - T_FORCE))
            cmd["ankle"] = min(cap, cmd["ankle"] + 1.2 * late)
            cmd["hip"] = min(0.0, cmd["hip"] + 0.8 * max(0.0, late - 0.25))
            return cmd

    # Flight clock tied to the attitude, not to the noisy lift-off moment
    if "t_mark" not in mem and rot >= ROT_MARK:
        mem["t_mark"] = t
    if "t_mark" in mem:
        since = t - mem["t_mark"]
    else:
        since = 0.0
    tl = FALL_TIME - since

    # Knee and ankle throw the body away from the edge, then the hips add spin
    if mem["phase"] == "push":
        dt = t - mem["t_push"]
        extended = obs["knee"] < -0.85 and obs["hip"] > 0.3
        light = dt >= 0.10 and acc < 0.4
        if (light or (dt >= 0.06 and extended) or dt >= PUSH_MAX
                or rot > ROT_LEAVE):
            mem["phase"] = "tuck"
            if "t_mark" not in mem:
                mem["t_mark"] = t
                since = 0.0
                tl = FALL_TIME
        else:
            hip = -0.30 if dt < HIP_DELAY else 2.5
            return {"hip": hip, "knee": -2.5, "ankle": 2.5,
                    "neck": 1.05, "head": 1.57}

    # Tuck: pull the feet clear first, fold the hips only if spin is short
    if mem["phase"] == "tuck":
        final = rot + 0.60 * rate * max(0.0, tl)
        if (rot > 195.0 and final >= 362.0) or tl <= OPEN_TIME:
            mem["phase"] = "open"
            mem["t_open"] = t
        else:
            hip = 0.5
            if rot > ROT_FOLD and final < 345.0:
                hip = 2.0
            return {"hip": hip, "knee": -2.4,
                    "ankle": drive(0.0, obs["ankle"], 0.8),
                    "neck": 1.05, "head": 1.57}

    # Unfold and reach for the mat
    if mem["phase"] == "open":
        since_open = t - mem["t_open"]
        hit = acc > 3.0 and since > 0.22 and since_open > 0.05
        if hit or since > 0.42:
            mem["phase"] = "land"
        else:
            return landing_pose(obs, tl)

    # The learned policy catches and holds the landing
    return {"balance": True}
