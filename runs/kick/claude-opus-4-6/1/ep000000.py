import math

def act(obs, mem):
    if "state" not in mem:
        mem["state"] = "search"
        mem["search_dir"] = 1.0
        mem["search_start_time"] = obs["time_s"]
        mem["stop_start"] = None
        mem["kick_side"] = None
        mem["approach_lost_time"] = None
        mem["last_ball_fwd"] = None
        mem["last_ball_left"] = None
        mem["scan_head"] = 0.3
        mem["scan_up"] = True
        mem["settled_time"] = None

    state = mem["state"]
    result = {"vx": 0.0, "wz": 0.0, "head_down": 0.3, "kick": None}

    if obs["kicking"]:
        return result

    ball_visible = obs["ball_visible"]
    ball_fwd = obs["ball_forward_m"]
    ball_left = obs["ball_left_m"]
    ball_age = obs["ball_age_s"]

    ball_fresh = ball_fwd is not None and (ball_age is not None and ball_age < 2.0)

    if ball_fresh:
        mem["last_ball_fwd"] = ball_fwd
        mem["last_ball_left"] = ball_left
        mem["approach_lost_time"] = None

    # Search state: scan for the ball
    if state == "search":
        # Nod head up and down to scan
        if mem["scan_up"]:
            mem["scan_head"] -= 0.05
            if mem["scan_head"] <= 0.0:
                mem["scan_up"] = False
        else:
            mem["scan_head"] += 0.05
            if mem["scan_head"] >= 0.55:
                mem["scan_up"] = True

        result["head_down"] = mem["scan_head"]
        result["wz"] = mem["search_dir"] * 0.8

        if ball_fresh:
            mem["state"] = "approach"
            mem["settled_time"] = None

        return result

    # Approach state: walk toward the ball
    if state == "approach":
        if not ball_fresh:
            if mem["approach_lost_time"] is None:
                mem["approach_lost_time"] = obs["time_s"]
            if obs["time_s"] - mem["approach_lost_time"] > 3.0:
                mem["state"] = "search"
                mem["search_start_time"] = obs["time_s"]
                return result
            # Use last known position
            if mem["last_ball_fwd"] is not None:
                ball_fwd = mem["last_ball_fwd"]
                ball_left = mem["last_ball_left"]
            else:
                mem["state"] = "search"
                return result
        
        result["head_down"] = 0.35

        dist = math.sqrt(ball_fwd**2 + ball_left**2)
        angle_to_ball = math.atan2(ball_left, ball_fwd)

        # Decide kick side based on ball lateral position
        if ball_left >= 0:
            mem["kick_side"] = "left"
            target_left = 0.04
            target_fwd = 0.08
        else:
            mem["kick_side"] = "right"
            target_left = -0.04
            target_fwd = 0.08

        # Check if in kick position
        fwd_ok = abs(ball_fwd - target_fwd) < 0.03
        left_ok = abs(ball_left - target_left) < 0.025

        if fwd_ok and left_ok and ball_fresh:
            mem["state"] = "stop_for_kick"
            mem["stop_start"] = obs["time_s"]
            result["vx"] = 0.0
            result["wz"] = 0.0
            return result

        # Navigate toward kick position
        # We want the ball at (target_fwd, target_left) relative to us
        # Error: where ball is minus where we want it
        err_fwd = ball_fwd - target_fwd
        err_left = ball_left - target_left

        # Turn to face approach direction
        if dist > 0.25:
            # Far away: face the ball and walk
            if abs(angle_to_ball) > 0.2:
                result["wz"] = max(-1.5, min(1.5, angle_to_ball * 3.0))
                result["vx"] = 0.05
            else:
                result["vx"] = min(0.25, max(0.1, dist * 0.6))
                result["wz"] = max(-1.0, min(1.0, angle_to_ball * 2.0))
        else:
            # Close: fine positioning
            # Turn to reduce lateral error
            if abs(err_left) > 0.02:
                result["wz"] = max(-0.8, min(0.8, err_left * 6.0))
            
            if err_fwd > 0.03:
                result["vx"] = min(0.12, err_fwd * 0.8)
            elif err_fwd < -0.02:
                result["vx"] = max(-0.1, err_fwd * 0.5)
            else:
                result["vx"] = 0.0

            # Look down more when close
            result["head_down"] = 0.45

        return result

    # Stop before kicking
    if state == "stop_for_kick":
        result["vx"] = 0.0
        result["wz"] = 0.0
        result["head_down"] = 0.0  # Level head for kick

        elapsed = obs["time_s"] - mem["stop_start"]

        if elapsed >= 0.6:
            # Verify ball is still in kick range
            if ball_fresh:
                if mem["kick_side"] == "left":
                    in_fwd = 0.04 <= ball_fwd <= 0.12
                    in_left = 0.01 <= ball_left <= 0.08
                else:
                    in_fwd = 0.04 <= ball_fwd <= 0.12
                    in_left = -0.08 <= ball_left <= -0.01

                if in_fwd and in_left:
                    result["kick"] = mem["kick_side"]
                    mem["state"] = "done"
                    return result

            # Not in position, go back to approach
            mem["state"] = "approach"
            mem["settled_time"] = None
            return result

        return result

    # Done state: just stand still
    if state == "done":
        return result

    return result
