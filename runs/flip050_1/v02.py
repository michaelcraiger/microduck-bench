import math

D2R = math.pi / 180.0

# What the version 1 trace showed:
#  * Starting the crouch from the raw initial pose sagged forward (-20 deg) and
#    needed a rescue. Starting from the balance policy's stance worked.
#  * The crouch was too deep: the upper legs touched the platform and the ankle
#    was already at its stop (1.58), so it had no push left.
#  * Hip drive from the first instant spun the trunk but stalled its backward
#    travel (x only -0.02 -> -0.03 in 0.08 s). The last platform contact came at
#    about 250 deg, probably the head hitting the platform.
#  * The flight clock started too late, so the legs could unfold too late.
# Sole is flat when hip - knee + ankle = trunk lean (rad); positive knee crouches.
STAND = {"hip": -0.458, "knee": -0.005, "ankle": 0.453, "neck": 0.349, "head": 0.349}
CROUCH = {"hip": -0.55, "knee": 0.40, "ankle": 1.12, "neck": 0.349, "head": 0.349}

T_SETTLE = 0.50      # minimum time on the balance policy before the crouch (s)
D_CROUCH = 0.24      # crouch ramp (s)
PUSH_ROT = 34.0      # predicted backward lean (deg) that fires the push
PUSH_LEAD = 0.04     # servo delay compensation (s)
HIP_DELAY = 0.035    # legs extend first, then the hips add spin (s)
PUSH_MAX = 0.18      # longest push (s)
ROT_MARK = 55.0      # the flight clock starts at this rotation (deg)
FALL_TIME = 0.32     # from ROT_MARK to touchdown (s)
OPEN_TIME = 0.155    # time needed to unfold the legs (s)
HEAD_TIME = 0.10     # head stays tucked until this long before touchdown (s)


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
        "hip": drive(hip, obs["hip"], 0.6),
        "knee": drive(knee, obs["knee"], 0.6),
        "ankle": drive(ankle, obs["ankle"], 0.3),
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

    # Shallow crouch, then topple backward over the heels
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
            # Lean harder and harder until the topple really starts
            cmd["ankle"] = min(2.0, cmd["ankle"] + 1.2 * late)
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

    # Leg extension throws the body away from the edge, then the hips add spin
    if mem["phase"] == "push":
        dt = t - mem["t_push"]
        extended = obs["knee"] < -0.85 and obs["hip"] > 0.3
        light = dt >= 0.10 and acc < 0.4
        if light or (dt >= 0.06 and extended) or dt >= PUSH_MAX or rot > 100.0:
            mem["phase"] = "tuck"
            if "t_mark" not in mem:
                mem["t_mark"] = t
                since = 0.0
                tl = FALL_TIME
        else:
            hip = -0.30 if dt < HIP_DELAY else 2.5
            return {"hip": hip, "knee": -2.5, "ankle": 2.5,
                    "neck": 1.05, "head": 1.57}

    # Tuck B: the legs simply keep folding the way they already swing
    if mem["phase"] == "tuck":
        final = rot + 0.60 * rate * max(0.0, tl)
        if (rot > 200.0 and final >= 362.0) or tl <= OPEN_TIME:
            mem["phase"] = "open"
            mem["t_open"] = t
        else:
            return {"hip": 2.4, "knee": -2.4, "ankle": 0.0,
                    "neck": 1.05, "head": 1.57}

    # Unfold and reach for the mat
    if mem["phase"] == "open":
        since_open = t - mem["t_open"]
        hit = acc > 3.0 and since > 0.24 and since_open > 0.05
        if hit or since > 0.44:
            mem["phase"] = "land"
        else:
            return landing_pose(obs, tl)

    # The learned policy catches and holds the landing
    return {"balance": True}
