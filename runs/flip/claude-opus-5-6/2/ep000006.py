import math


def act(obs, mem):
    # Sole flat on the ground  =>  body pitch (rad, + backward) = hip - knee + ankle.
    # Both earlier versions fell FORWARD: the robot starts pitched about -9 deg with
    # its com near the toes, and folding the legs pitched it further forward.
    # Now: first move the com back (heavy head back + plantarflexion), crouch only
    # once the body is really moving backward, then topple, push, tuck, open, land.
    t = obs["time_s"]
    rot = obs["rotation_deg"]
    rate = obs["rate_dps"]
    acc = obs["accel_g"]
    hip = obs["hip"]
    knee = obs["knee"]
    ank = obs["ankle"]

    def clip(x, lo, hi):
        return max(lo, min(hi, x))

    if "phase" not in mem:
        mem["phase"] = "lean"
        mem["t0"] = t
        mem["t_air"] = t
        mem["c"] = 0.0

    def go(name):
        mem["phase"] = name
        mem["t0"] = t

    HIP_S, KNEE_S = -0.458, -0.005
    HIP_C, KNEE_C = 0.0, 0.60
    T_LAND = 0.38      # expected time from start of tuck to touchdown
    ROT_LAND = 343.0   # desired rotation at touchdown

    # ---------- phase transitions ----------
    if mem["phase"] == "recover":
        s = t - mem["t0"]
        if s > 0.5 and -8.0 < rot < 12.0 and abs(rate) < 40.0 and t < 2.8:
            mem["c"] = 0.0
            go("lean")

    if mem["phase"] == "lean":
        if rot < -20.0:
            go("recover")          # falling forward: catch it and try again
        elif rot > 12.0 and rot + 0.04 * rate > 32.0:
            go("push")

    if mem["phase"] == "push":
        s = t - mem["t0"]
        airborne = s >= 0.08 and acc < 0.35
        extended = s >= 0.06 and knee < -0.60
        if s >= 0.14 or airborne or extended or (s >= 0.05 and rot > 80.0):
            go("tuck")
            mem["t_air"] = t

    if mem["phase"] == "tuck":
        since = t - mem["t_air"]
        remaining = max(0.0, T_LAND - since)
        # the spin slows to roughly 60% once the body has opened
        first = min(remaining, 0.06)
        pred = rot + rate * (first + 0.6 * (remaining - first))
        if (since > 0.10 and rot > 170.0 and pred >= ROT_LAND) \
                or remaining < 0.12:
            go("open")

    if mem["phase"] == "open":
        since = t - mem["t_air"]
        if (since > 0.26 and acc > 3.0) or since > 0.62:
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

        # heel lift angle: > 0 means standing on the toes, < 0 toes are up
        lift = hip - knee + ank - math.radians(rot)
        lead = 0.32 + 0.25 * late - 2.0 * lift
        if 0.0 < c < 1.0:
            lead += 0.25           # the ankle has to follow the leg fold
        if rot > 10.0:
            lead += 0.25           # committed: help the topple along
        lead = clip(lead, 0.05, 0.9)

        # head goes back smoothly: shifts the com about 15 mm backward
        b = clip((s + 0.02) / 0.32, 0.0, 1.0)
        b = b * b * (3.0 - 2.0 * b)
        return {"hip": HIP_S + c * (HIP_C - HIP_S) + 0.4 * late,
                "knee": KNEE_S + c * (KNEE_C - KNEE_S),
                "ankle": clip(ank + lead, -0.6, 2.3),
                "neck": 0.349 + b * 0.68,
                "head": 0.349}

    if ph == "push":
        # hip +, knee -, ankle + all extend the leg and turn the trunk backward
        return {"hip": 0.8, "knee": -2.5, "ankle": 2.5,
                "neck": 1.4, "head": 2.0}

    if ph == "tuck":
        return {"hip": -2.5 if hip > -1.25 else -1.55,
                "knee": 2.5 if knee < 1.2 else 1.55,
                "ankle": 0.0,
                "neck": 1.5 if obs["neck"] < 0.8 else 1.05,
                "head": 2.2 if obs["head"] < 1.2 else 1.55}

    if ph in ("open", "land"):
        if ph == "open":
            remaining = max(0.0, T_LAND - (t - mem["t_air"]))
            pred = rot + 0.7 * rate * remaining
            mem["e"] = math.radians(clip(pred - 360.0, -55.0, 15.0))
        e = mem.get("e", -0.3)
        # feet somewhat behind the com to absorb backward spin and travel,
        # sole parallel to the mat
        knee_goal = 0.10
        hip_goal = clip(HIP_S + e + 0.25, -1.5, 0.25)
        ankle_goal = clip(e - hip_goal + knee_goal, -1.2, 1.2)
        hip_t, knee_t = hip_goal, knee_goal
        if ph == "open":
            # overshoot the targets to unfold faster
            if knee > knee_goal + 0.5:
                knee_t = -1.5
            if hip < hip_goal - 0.5:
                hip_t = hip_goal + 0.8
        return {"hip": hip_t, "knee": knee_t, "ankle": ankle_goal,
                "neck": 0.349, "head": 0.349}

    # "recover" and "balance"
    return {"balance": True}
