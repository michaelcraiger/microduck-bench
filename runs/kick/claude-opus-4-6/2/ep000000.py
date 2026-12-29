import math

def act(obs, mem):
    if "state" not in mem:
        mem["state"] = "search"
        mem["search_dir"] = 1.0
        mem["search_start_time"] = obs["time_s"]
        mem["stop_start"] = None
        mem["kick_side"] = None
        mem["approach_lost_time"] = None
        mem["last_ball_forward"] = None
        mem["last_ball_left"] = None
        mem["scan_head_phase"] = 0
        mem["search_turn_total"] = 0.0
        mem["walk_to_ball_start"] = None

    state = mem["state"]
    t = obs["time_s"]
    ball_visible = obs["ball_visible"]
    ball_fwd = obs["ball_forward_m"]
    ball_left = obs["ball_left_m"]
    ball_age = obs["ball_age_s"]
    kicking = obs["kicking"]

    result = {"vx": 0.0, "wz": 0.0, "head_down": 0.3, "kick": None}

    if kicking:
        return result

    # Update last known ball position when visible
    if ball_fwd is not None:
        mem["last_ball_forward"] = ball_fwd
        mem["last_ball_left"] = ball_left

    # ---- STATE: SEARCH ----
    if state == "search":
        # Scan head up and down while turning
        cycle = (t * 0.5) % 1.0
        if cycle < 0.5:
            result["head_down"] = 0.5
        else:
            result["head_down"] = 0.15

        result["wz"] = mem["search_dir"] * 1.0
        result["vx"] = 0.0

        if ball_visible and ball_fwd is not None:
            mem["state"] = "approach"
            mem["approach_lost_time"] = None

    # ---- STATE: APPROACH ----
    elif state == "approach":
        if ball_fwd is None or (ball_age is not None and ball_age > 3.0):
            # Lost the ball for too long, go back to search
            if mem["approach_lost_time"] is None:
                mem["approach_lost_time"] = t
            if t - mem["approach_lost_time"] > 4.0:
                mem["state"] = "search"
                mem["search_dir"] *= -1
                mem["search_start_time"] = t
                return result
            # Try to look toward last known position
            result["head_down"] = 0.4
            result["wz"] = 0.0
            result["vx"] = 0.0
            return result

        mem["approach_lost_time"] = None

        dist = math.sqrt(ball_fwd**2 + ball_left**2)
        angle_to_ball = math.atan2(ball_left, ball_fwd)

        # Decide which foot to kick with based on ball side
        if ball_left >= 0:
            kick_side = "left"
            # Target: ball at ~0.08m forward, ~0.04m left
            target_fwd = 0.08
            target_left = 0.04
        else:
            kick_side = "right"
            # Target: ball at ~0.08m forward, ~-0.04m right
            target_fwd = 0.08
            target_left = -0.04

        mem["kick_side"] = kick_side

        # Adjust head tilt based on distance
        if dist > 0.4:
            result["head_down"] = 0.2
        elif dist > 0.2:
            result["head_down"] = 0.35
        else:
            result["head_down"] = 0.5

        # Check if we're in kick position
        fwd_err = ball_fwd - target_fwd
        left_err = ball_left - target_left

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

        # Navigate toward the ball
        # First priority: face the ball roughly
        if abs(angle_to_ball) > 0.3 and dist > 0.15:
            # Turn toward ball
            turn_speed = max(-1.5, min(1.5, angle_to_ball * 3.0))
            result["wz"] = turn_speed
            # Walk slowly if roughly aligned
            if abs(angle_to_ball) < 0.6:
                result["vx"] = 0.1
            else:
                result["vx"] = 0.0
        elif dist > 0.20:
            # Walk toward ball with mild corrections
            result["vx"] = min(0.25, max(0.12, dist * 0.6))
            result["wz"] = max(-1.0, min(1.0, angle_to_ball * 2.5))
        else:
            # Close range: fine positioning
            # We need to line up so ball is at target offset
            # Adjust lateral position by turning
            result["wz"] = max(-0.8, min(0.8, left_err * 6.0))

            if abs(fwd_err) > 0.02:
                result["vx"] = max(-0.1, min(0.15, fwd_err * 1.5))
            else:
                result["vx"] = 0.0

    # ---- STATE: STOP BEFORE KICK ----
    elif state == "stop_before_kick":
        result["vx"] = 0.0
        result["wz"] = 0.0
        result["head_down"] = 0.0  # Level head required for kick

        elapsed = t - mem["stop_start"]

        if elapsed >= 0.6:
            # Check ball is still in range (use last known)
            bf = ball_fwd if ball_fwd is not None else mem.get("last_ball_forward")
            bl = ball_left if ball_left is not None else mem.get("last_ball_left")

            if bf is not None:
                kick_side = mem["kick_side"]
                in_fwd = 0.04 <= bf <= 0.12
                if kick_side == "left":
                    in_left = 0.01 <= bl <= 0.075
                else:
                    in_left = -0.075 <= bl <= -0.01

                if in_fwd and in_left:
                    result["kick"] = kick_side
                    mem["state"] = "post_kick"
                    return result

            # Ball moved or not in position, go back to approach
            mem["state"] = "approach"

    # ---- STATE: POST KICK ----
    elif state == "post_kick":
        result["vx"] = 0.0
        result["wz"] = 0.0
        result["head_down"] = 0.3

    return result
