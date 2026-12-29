import math

def act(obs, mem):
    if "state" not in mem:
        mem["state"] = "search"
        mem["search_dir"] = 1.0
        mem["stop_start"] = None
        mem["kick_side"] = None
        mem["turn_accumulator"] = 0.0

    state = mem["state"]
    result = {"vx": 0.0, "wz": 0.0, "head_down": 0.3, "kick": None}

    if obs["kicking"]:
        return result

    ball_fwd = obs["ball_forward_m"]
    ball_left = obs["ball_left_m"]
    ball_age = obs["ball_age_s"]

    ball_fresh = (ball_fwd is not None and ball_age is not None and ball_age < 1.5)
    ball_stale = (ball_fwd is not None and ball_age is not None and ball_age < 4.0)

    # --- SEARCH ---
    if state == "search":
        result["head_down"] = 0.4
        result["wz"] = mem["search_dir"] * 1.5
        result["vx"] = 0.15

        if ball_fresh:
            mem["state"] = "turn_to_ball"
        elif ball_stale:
            mem["state"] = "turn_to_ball"
        return result

    # --- TURN TO BALL ---
    if state == "turn_to_ball":
        if not ball_stale:
            mem["state"] = "search"
            mem["search_dir"] *= -1.0
            return result

        result["head_down"] = 0.4
        angle = math.atan2(ball_left, ball_fwd)
        dist = math.sqrt(ball_fwd**2 + ball_left**2)

        if abs(angle) < 0.15 or dist < 0.20:
            mem["state"] = "approach"
            return result

        result["wz"] = max(-1.5, min(1.5, angle * 3.0))
        result["vx"] = 0.1
        return result

    # --- APPROACH ---
    if state == "approach":
        if not ball_stale:
            mem["state"] = "search"
            mem["search_dir"] *= -1.0
            return result

        dist = math.sqrt(ball_fwd**2 + ball_left**2)
        angle = math.atan2(ball_left, ball_fwd)

        # Decide kick side
        if ball_left >= 0:
            kick_side = "left"
            sweet_left = 0.04
        else:
            kick_side = "right"
            sweet_left = -0.04
        sweet_fwd = 0.08

        # Check if in kick zone (generous)
        in_fwd = 0.04 <= ball_fwd <= 0.12
        if kick_side == "left":
            in_left = 0.01 <= ball_left <= 0.07
        else:
            in_left = -0.07 <= ball_left <= -0.01

        if in_fwd and in_left and ball_fresh:
            mem["state"] = "stop_for_kick"
            mem["stop_start"] = obs["time_s"]
            mem["kick_side"] = kick_side
            result["vx"] = 0.0
            result["wz"] = 0.0
            result["head_down"] = 0.0
            return result

        # Head tilt based on distance
        if dist < 0.25:
            result["head_down"] = 0.5
        else:
            result["head_down"] = 0.35

        # Far: walk toward ball
        if dist > 0.22:
            result["wz"] = max(-1.5, min(1.5, angle * 2.5))
            speed = max(0.2, min(0.3, dist * 0.8))
            if abs(angle) > 0.4:
                speed = 0.1
            result["vx"] = speed
        else:
            # Close: fine alignment
            err_fwd = ball_fwd - sweet_fwd
            err_left = ball_left - sweet_left

            if abs(err_left) > 0.015:
                result["wz"] = max(-1.0, min(1.0, err_left * 5.0))

            if err_fwd > 0.02:
                result["vx"] = max(0.15, min(0.2, err_fwd * 2.0))
            elif err_fwd < -0.02:
                result["vx"] = -0.15
            else:
                result["vx"] = 0.0

        return result

    # --- STOP FOR KICK ---
    if state == "stop_for_kick":
        result["vx"] = 0.0
        result["wz"] = 0.0
        result["head_down"] = 0.0

        elapsed = obs["time_s"] - mem["stop_start"]

        if elapsed >= 0.8:
            kick_side = mem["kick_side"]
            # Check ball still in range (use fresh or recent)
            if ball_fwd is not None and ball_age is not None and ball_age < 3.0:
                if kick_side == "left":
                    ok_fwd = 0.03 <= ball_fwd <= 0.14
                    ok_left = -0.01 <= ball_left <= 0.08
                else:
                    ok_fwd = 0.03 <= ball_fwd <= 0.14
                    ok_left = -0.08 <= ball_left <= 0.01

                if ok_fwd and ok_left:
                    result["kick"] = kick_side
                    mem["state"] = "done"
                    return result

            # Timeout: go back to approach
            if elapsed > 2.0:
                mem["state"] = "approach"
            return result

        return result

    # --- DONE ---
    if state == "done":
        return result

    return result
