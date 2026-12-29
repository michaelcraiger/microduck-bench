import math

D2R = math.pi / 180.0

# What the version 6 traces showed:
#  * Touchdown came 0.25 s after the 55 deg mark, not 0.27 s. The forecast said
#    about 360 deg when the legs opened, but the robot landed at 339, leaning
#    forward. The flight clock is corrected.
#  * With the honest clock the spin is about 20 deg short, so the hip drive ramp
#    starts a little earlier (between version 4, too fast, and version 6).
#  * The last platform contact came near 168 deg: hip fold plus a toe still
#    pointed (ankle 1.5) swept the foot over the platform. The toe now retracts
#    one step earlier and the hips wait until the feet are clear.
#  * The knee was still at about -0.6 at touchdown, which put the feet behind the
#    com. The legs now unfold with stronger commands and from a smaller fold.
# Sole is flat when hip - knee + ankle = trunk lean (rad); positive knee crouches.
STAND = {"hip": -0.458, "knee": -0.005, "ankle": 0.453, "neck": 0.349, "head": 0.349}
CROUCH = {"hip": -0.55, "knee": 0.20, "ankle": 0.92, "neck": 0.349, "head": 0.349}

NECK_TUCK = 2.5      # overshoot: pushes the neck against its 1.05 stop
HEAD_TUCK = 2.4      # overshoot: pushes the head against its 1.57 stop

T_SETTLE = 0.50      # minimum time on the balance policy before the crouch (s)
D_CROUCH = 0.24      # crouch ramp (s)
ANKLE_CAP = 1.36     # lean limit that keeps ankle travel for the push (rad)
T_FORCE = 0.80       # after this long, lean with the full ankle range (s)
PUSH_ROT = 32.0      # predicted backward lean (deg) that fires knee and ankle
PUSH_LEAD = 0.04     # servo delay compensation (s)
HIP_ROT_A = 51.0     # predicted rotation where the hip drive starts (deg)
HIP_ROT_B = 77.0     # predicted rotation where the hip drive is full (deg)
TOE_ROT = 100.0      # predicted rotation where the toe starts to retract (deg)
PUSH_MAX = 0.24      # longest push (s)
ROT_LEAVE = 85.0     # past this rotation the feet must get out of the way (deg)
ROT_FOLD = 150.0     # past this rotation the hips may fold (deg)
ROT_OPEN = 180.0     # earliest normal rotation for opening the legs (deg)
ROT_OPEN_FAST = 160.0  # earliest opening when there is far too much spin (deg)
ROT_MARK = 55.0      # the flight clock starts at this rotation (deg)
FALL_TIME = 0.25     # from ROT_MARK to touchdown (s)
OPEN_TIME = 0.14     # time needed to unfold the legs (s)
SPIN_GAIN = 0.78     # average future spin / current spin, including unfolding
FINAL_AIM = 356.0    # forecast the tuck depth regulates towards (deg)
FINAL_OK = 356.0     # forecast above this: open the legs already (deg)
FINAL_FAST = 370.0   # forecast above this: open as early as possible (deg)
HEAD_TIME = 0.02     # head stays tucked until this long before touchdown (s)
HEAD_CLEAR = 325.0   # or until the head has swung past the wall (deg)


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def mix(a, b, s):
    s = clamp(s, 0.0, 1.0)
    return {k: a[k] + (b[k] - a[k]) * s for k in a}


def drive(target, measured, gain):
    # Overshoot the target in proportion to the remaining error.
    return clamp(target + gain * (target - measured), -2.5, 2.5)


def landing_pose(obs, tl):
    # Sole level with the mat at the predicted touchdown attitude.
    rot = obs["rotation_deg"]
    rate = obs["rate_dps"]
    pred = rot + 0.75 * rate * clamp(tl, 0.02, 0.16)
    err = clamp((pred - 360.0) * D2R, -0.8, 0.6)
    # Short of a full turn the body leans forward: reach further forward
    reach = 1.25 * err if err < 0.0 else err
    hip = clamp(-0.32 + reach, -1.3, 0.4)
    knee = 0.15
    ankle = clamp(err - hip + knee, -1.4, 1.4)
    cmd = {
        "hip": drive(hip, obs["hip"], 1.5),
        "knee": drive(knee, obs["knee"], 1.8),
        "ankle": drive(ankle, obs["ankle"], 0.6),
    }
    if tl > HEAD_TIME and rot < HEAD_CLEAR:
        # Keep the head folded while it swings past the platform wall
        cmd["neck"] = NECK_TUCK
        cmd["head"] = HEAD_TUCK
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
        light = dt >= 0.12 and acc < 0.4
        if (light or (dt >= 0.06 and extended) or dt >= PUSH_MAX
                or rot > ROT_LEAVE):
            mem["phase"] = "tuck"
            if "t_mark" not in mem:
                mem["t_mark"] = t
                since = 0.0
                tl = FALL_TIME
        else:
            # Smooth hip drive: no jump in spin from one control step
            pred = rot + PUSH_LEAD * rate
            s = clamp((pred - HIP_ROT_A) / (HIP_ROT_B - HIP_ROT_A), 0.0, 1.0)
            if dt >= 0.14:
                s = 1.0
            s = max(s, mem.get("hip_s", 0.0))
            mem["hip_s"] = s
            # The command acts late, so retract the toe just before lift-off
            ankle = -1.0 if pred > TOE_ROT else 2.5
            return {"hip": -0.30 + 2.80 * s, "knee": -2.5, "ankle": ankle,
                    "neck": NECK_TUCK, "head": HEAD_TUCK}

    # Tuck: pull the feet clear first, then fold only as the spin requires
    if mem["phase"] == "tuck":
        final = rot + SPIN_GAIN * rate * max(0.0, tl)
        ready = rot > ROT_OPEN and final >= FINAL_OK
        too_fast = rot > ROT_OPEN_FAST and final >= FINAL_FAST
        if ready or too_fast or tl <= OPEN_TIME:
            mem["phase"] = "open"
            mem["t_open"] = t
        else:
            hip = 0.15
            knee = -2.4
            if rot > ROT_FOLD:
                hip = clamp(0.2 + 0.03 * (FINAL_AIM - final), 0.0, 1.0)
                if final > FINAL_OK:
                    knee = -1.4     # spin is enough: stay easy to unfold
            return {"hip": hip, "knee": knee,
                    "ankle": drive(0.0, obs["ankle"], 1.5),
                    "neck": NECK_TUCK, "head": HEAD_TUCK}

    # Unfold and reach for the mat
    if mem["phase"] == "open":
        since_open = t - mem["t_open"]
        hit = acc > 3.0 and since > 0.20 and since_open > 0.05
        if hit or since > 0.38:
            mem["phase"] = "land"
        else:
            return landing_pose(obs, tl)

    # The learned policy catches and holds the landing
    return {"balance": True}
