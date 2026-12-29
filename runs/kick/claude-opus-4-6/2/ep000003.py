import math

def act(obs, mem):
    if "state" not in mem:
        mem["state"] = "search"
        mem["search_dir"] = 1.0
        mem["stop_start"] = None
        mem["kick_side"] = None
        mem["search_phase"] = 0
        mem["aligned_time"] = None
        mem["approach_start"] = None
        mem["search_walk_start"] = None

    state = mem["state"]
    t = obs["time_s"]
    ball_visible = obs["ball_visible"]
    ball_fwd = obs["ball_forward_m"]
    ball_left = obs["ball_left_m"]
    ball_age = obs["ball_age_s"]
    kicking = obs["kicking"]

    result = {"vx": 0.0, "wz": 0.0, "head_down": 0.4, "kick": None}

    if kicking:
        return result

    # ---- STATE: SEARCH ----
    if state == "search":
        result["head_down"] = 0.45

        phase = mem["search_phase"]
        if phase == 0:
            # Spin in place to scan 360 degrees
            result["wz"] = 1.5
            result["vx"] = 0.0
            if "spin_start" not in mem:
                mem["spin_start"] = t
                mem["spin_start_yaw"] = obs["yaw_rad"]
            # Check if we've completed roughly a full rotation
            elapsed = t - mem["spin_start"]
            if elapsed > 15.0:
                # Haven't found it spinning, walk forward and try again
                mem["search_phase"] = 1
                mem["search_walk_start"] = t
        elif phase == 1:
            # Walk forward to change position
            result["vx"] = 0.25
            result["wz"] = 0.0
            result["head_down"] = 0.35
            if t - mem["search_walk_start"] > 4.0:
                mem["search_phase"] = 2
                mem["spin_start"] = t
        elif phase == 2:
            # Spin again
            result["wz"] = -1.5
            result["vx"] = 0.0
            elapsed = t - mem["spin_start"]
            if elapsed > 15.0:
                mem["search_phase"] = 3
                mem["search_walk_start"] = t
        else:
            # Walk in another direction
            result["vx"] = 0.25
            result["wz"] = 0.8
            if t - mem["search_walk_start"] > 4.0:
                mem["search_phase"] = 0
                mem["spin_start"] = t

        if ball_visible and ball_fwd is not None:
            mem["state"] = "approach"
            mem["approach_start"] = t

    # ---- STATE: APPROACH ----
    elif state == "approach":
        if ball_fwd is None or (ball_age is not None and ball_age > 5.0):
            mem["state"] = "search"
            mem["search_phase"] = 0
            mem["spin_start"] = t
            return result

        dist = math.sqrt(ball_fwd**2 + ball_left**2)
        angle_to_ball = math.atan2(ball_left, ball_fwd)

        # Head tilt based on distance
        if dist > 0.5:
            result["head_down"] = 0.25
        elif dist > 0.3:
            result["head_down"] = 0.35
        elif dist > 0.15:
            result["head_down"] = 0.5
        else:
            result["head_down"] = 0.55

        # Choose kick side
        if ball_left >= 0:
            kick_side = "left"
            target_fwd = 0.08
            target_left = 0.04
        else:
            kick_side = "right"
            target_fwd = 0.08
            target_left = -0.04

        mem["kick_side"] = kick_side

        # Check kick position
        in_fwd = 0.05 <= ball_fwd <= 0.11
        if kick_side == "left":
            in_left = 0.015 <= ball_left <= 0.07
        else:
            in_left = -0.07 <= ball_left <= -0.015

        if in_fwd and in_left:
            mem["state"] = "stop_before_kick"
            mem["stop_start"] = t
            result["vx"] = 0.0
            result["wz"] = 0.0
            result["head_down"] = 0.0
            return result

        # Far away: turn to face then walk
        if dist > 0.25:
            if abs(angle_to_ball) > 0.25:
                result["wz"] = max(-1.5, min(1.5, angle_to_ball * 4.0))
                if abs(angle_to_ball) < 0.5:
                    result["vx"] = 0.15
                else:
                    result["vx"] = 0.0
            else:
                result["vx"] = min(0.3, max(0.15, dist * 0.5))
                result["wz"] = max(-1.0, min(1.0, angle_to_ball * 3.0))
        else:
            # Close range fine positioning
            fwd_err = ball_fwd - target_fwd
            left_err = ball_left - target_left

            # Lateral correction via turning
            if abs(left_err) > 0.02:
                result["wz"] = max(-1.0, min(1.0, left_err * 8.0))
            
            # Forward/backward
            if fwd_err > 0.03:
                result["vx"] = min(0.15, fwd_err * 2.0)
            elif fwd_err < -0.02:
                result["vx"] = max(-0.1, fwd_err * 2.0)
            else:
                result["vx"] = 0.0

            # Timeout: if stuck in approach too long, try kicking anyway
            if t - mem["approach_start"] > 25.0 and 0.03 <= ball_fwd <= 0.13:
                if (kick_side == "left" and ball_left > 0) or (kick_side == "right" and ball_left < 0):
                    mem["state"] = "stop_before_kick"
                    mem["stop_start"] = t
                    result["vx"] = 0.0
                    result["wz"] = 0.0
                    result["head_down"] = 0.0
                    return result

    # ---- STATE: STOP BEFORE KICK ----
    elif state == "stop_before_kick":
        result["vx"] = 0.0
        result["wz"] = 0.0
        result["head_down"] = 0.0

        elapsed = t - mem["stop_start"]
        if elapsed >= 0.8:
            result["kick"] = mem["kick_side"]
            mem["state"] = "post_kick"
            return result

    # ---- STATE: POST KICK ----
    elif state == "post_kick":
        result["vx"] = 0.0
        result["wz"] = 0.0
        result["head_down"] = 0.3

    return result
