import math

def act(obs, mem):
    if "state" not in mem:
        mem["state"] = "search"
        mem["search_dir"] = 1
        mem["stop_start"] = None
        mem["kick_side"] = "left"
        mem["approach_start"] = None

    out = {"vx": 0.0, "wz": 0.0, "head_down": 0.3, "kick": None}

    if obs["kicking"]:
        return out

    ball_fwd = obs["ball_forward_m"]
    ball_left = obs["ball_left_m"]
    ball_age = obs["ball_age_s"]
    time_s = obs["time_s"]
    state = mem["state"]

    have_ball = (ball_fwd is not None and ball_age is not None and ball_age < 2.5)

    if state == "search":
        out["vx"] = 0.15
        out["wz"] = mem["search_dir"] * 1.5
        out["head_down"] = 0.30 + 0.15 * math.sin(time_s * 2.0)
        if have_ball:
            mem["state"] = "approach"
            mem["approach_start"] = time_s

    elif state == "approach":
        if not have_ball:
            mem["state"] = "search"
            return out

        dist = math.sqrt(ball_fwd ** 2 + ball_left ** 2)
        angle = math.atan2(ball_left, ball_fwd)

        if ball_left >= 0:
            mem["kick_side"] = "left"
            target_angle = 0.40
        else:
            mem["kick_side"] = "right"
            target_angle = -0.40

        in_fwd = 0.06 <= ball_fwd <= 0.12
        in_left_l = 0.01 <= ball_left <= 0.07
        in_left_r = -0.07 <= ball_left <= -0.01

        if in_fwd and (in_left_l or in_left_r):
            mem["kick_side"] = "left" if in_left_l else "right"
            mem["state"] = "stop_before_kick"
            mem["stop_start"] = time_s
            return {"vx": 0.0, "wz": 0.0, "head_down": 0.0, "kick": None}

        if ball_fwd < 0.04:
            out["vx"] = -0.20
            out["wz"] = 0.0
            out["head_down"] = 0.5
            return out

        if dist > 0.30:
            out["head_down"] = 0.30
            out["wz"] = max(-1.5, min(1.5, angle * 2.5))
            out["vx"] = max(0.10, 0.25 * max(0.3, math.cos(angle)))
        else:
            out["head_down"] = 0.50 if dist < 0.15 else 0.40
            angle_err = angle - target_angle
            out["wz"] = max(-1.5, min(1.5, angle_err * 3.0))
            out["vx"] = max(0.10, min(0.15, dist * 0.5))

        if mem["approach_start"] and time_s - mem["approach_start"] > 20:
            mem["state"] = "search"
            mem["search_dir"] *= -1
            mem["approach_start"] = None

    elif state == "stop_before_kick":
        out["vx"] = 0.0
        out["wz"] = 0.0
        out["head_down"] = 0.0
        if time_s - mem["stop_start"] >= 1.0:
            mem["state"] = "kick"

    elif state == "kick":
        out["kick"] = mem.get("kick_side", "right")
        out["head_down"] = 0.0
        mem["state"] = "post_kick"
        mem["kick_time"] = time_s

    elif state == "post_kick":
        out["head_down"] = 0.3
        if time_s - mem.get("kick_time", time_s) > 4.0:
            mem["state"] = "search"

    return out
