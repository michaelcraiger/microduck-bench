import math

def act(obs, mem):
    if "state" not in mem:
        mem["state"] = "search"
        mem["search_dir"] = 1
        mem["stop_start"] = None
        mem["kick_side"] = "left"
        mem["stop_count"] = 0
        mem["walk_start"] = None

    out = {"vx": 0.0, "wz": 0.0, "head_down": 0.3, "kick": None}

    if obs["kicking"]:
        return out

    ball_fwd = obs["ball_forward_m"]
    ball_left = obs["ball_left_m"]
    ball_age = obs["ball_age_s"]
    time_s = obs["time_s"]
    state = mem["state"]

    have_ball = ball_fwd is not None and ball_age is not None and ball_age < 1.5

    if state == "search":
        out["wz"] = mem["search_dir"] * 1.5
        out["vx"] = 0.0
        out["head_down"] = 0.35
        if have_ball:
            mem["state"] = "face_ball"

    elif state == "face_ball":
        if not have_ball:
            mem["state"] = "search"
            return out
        angle = math.atan2(ball_left, ball_fwd)
        if abs(angle) < 0.15:
            mem["state"] = "walk_to_ball"
            mem["walk_start"] = time_s
        else:
            out["wz"] = max(-1.5, min(1.5, angle * 3.0))
            out["vx"] = 0.0
            out["head_down"] = 0.35

    elif state == "walk_to_ball":
        if not have_ball:
            mem["state"] = "search"
            mem["search_dir"] *= -1
            return out

        dist = math.sqrt(ball_fwd ** 2 + ball_left ** 2)
        angle = math.atan2(ball_left, ball_fwd)

        if dist > 0.18:
            out["head_down"] = 0.30 if dist > 0.35 else 0.40
            out["vx"] = 0.30
            out["wz"] = max(-1.5, min(1.5, angle * 3.0))
        else:
            mem["state"] = "fine_align"
            mem["stop_count"] = 0

        if mem["walk_start"] and time_s - mem["walk_start"] > 25:
            mem["state"] = "search"
            mem["search_dir"] *= -1

    elif state == "fine_align":
        if not have_ball:
            mem["state"] = "search"
            mem["search_dir"] *= -1
            return out

        out["head_down"] = 0.50

        if ball_left >= 0:
            mem["kick_side"] = "left"
            target_left = 0.04
        else:
            mem["kick_side"] = "right"
            target_left = -0.04
        target_fwd = 0.08

        in_fwd = 0.05 <= ball_fwd <= 0.12
        in_left_l = 0.015 <= ball_left <= 0.07
        in_left_r = -0.07 <= ball_left <= -0.015

        if in_fwd and (in_left_l or in_left_r):
            mem["kick_side"] = "left" if in_left_l else "right"
            mem["state"] = "stop_before_kick"
            mem["stop_start"] = time_s
            return {"vx": 0.0, "wz": 0.0, "head_down": 0.0, "kick": None}

        fwd_err = ball_fwd - target_fwd
        left_err = ball_left - target_left

        if ball_fwd < 0.03:
            out["vx"] = -0.30
            out["wz"] = 0.0
        elif abs(left_err) > 0.03:
            out["wz"] = max(-1.0, min(1.0, left_err * 4.0))
            out["vx"] = 0.15
        elif abs(fwd_err) > 0.02:
            out["vx"] = 0.20 if fwd_err > 0 else -0.20
            out["wz"] = max(-0.5, min(0.5, left_err * 3.0))
        else:
            out["vx"] = 0.15
            out["wz"] = max(-0.5, min(0.5, left_err * 3.0))

        mem["stop_count"] += 1
        if mem["stop_count"] > 100:
            mem["state"] = "search"
            mem["search_dir"] *= -1

    elif state == "stop_before_kick":
        out["vx"] = 0.0
        out["wz"] = 0.0
        out["head_down"] = 0.0
        if time_s - mem["stop_start"] >= 0.8:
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
