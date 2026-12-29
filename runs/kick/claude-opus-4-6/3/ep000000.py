import math

def act(obs, mem):
    if "state" not in mem:
        mem["state"] = "search"
        mem["search_dir"] = 1.0
        mem["search_started"] = obs["time_s"]
        mem["last_seen_time"] = None
        mem["kick_side"] = None
        mem["stop_start"] = None
        mem["aligned"] = False
        mem["approach_stall"] = 0
        mem["last_ball_fwd"] = None
        mem["scan_phase"] = 0
        mem["head_sweep_dir"] = 1
        mem["head_angle"] = 0.3

    out = {"vx": 0.0, "wz": 0.0, "head_down": 0.3, "kick": None}

    if obs["kicking"]:
        return out

    state = mem["state"]
    ball_visible = obs["ball_visible"]
    ball_fwd = obs["ball_forward_m"]
    ball_left = obs["ball_left_m"]
    ball_age = obs["ball_age_s"]
    time_s = obs["time_s"]

    have_ball = ball_fwd is not None and ball_age is not None and ball_age < 2.0

    if ball_visible:
        mem["last_seen_time"] = time_s

    # State machine
    if state == "search":
        # Sweep head up and down while turning to find ball
        out["head_down"] = mem["head_angle"]
        mem["head_angle"] += mem["head_sweep_dir"] * 0.05
        if mem["head_angle"] > 0.55:
            mem["head_sweep_dir"] = -1
        elif mem["head_angle"] < 0.0:
            mem["head_sweep_dir"] = 1

        out["wz"] = mem["search_dir"] * 0.8
        out["vx"] = 0.0

        if have_ball:
            mem["state"] = "approach"
            mem["approach_stall"] = 0
            mem["last_ball_fwd"] = ball_fwd

    elif state == "approach":
        if not have_ball:
            mem["state"] = "search"
            mem["search_started"] = time_s
            return out

        dist = math.sqrt(ball_fwd**2 + ball_left**2)

        # Decide which foot to kick with based on ball side
        if ball_left >= 0:
            mem["kick_side"] = "left"
            target_left = 0.04
        else:
            mem["kick_side"] = "right"
            target_left = -0.04

        target_fwd = 0.08

        fwd_err = ball_fwd - target_fwd
        left_err = ball_left - target_left

        # Angle to ball
        angle_to_ball = math.atan2(ball_left, ball_fwd)

        # If far away, walk toward ball
        if dist > 0.25:
            out["head_down"] = 0.25
            out["wz"] = max(-1.5, min(1.5, angle_to_ball * 2.5))
            out["vx"] = 0.2
        elif dist > 0.15:
            out["head_down"] = 0.35
            out["wz"] = max(-1.5, min(1.5, angle_to_ball * 2.0))
            out["vx"] = 0.15
        else:
            # Close range alignment
            out["head_down"] = 0.45

            # Check if in kick position
            in_fwd = 0.04 <= ball_fwd <= 0.12
            if mem["kick_side"] == "left":
                in_left = 0.01 <= ball_left <= 0.07
            else:
                in_left = -0.07 <= ball_left <= -0.01

            if in_fwd and in_left:
                mem["state"] = "stop_before_kick"
                mem["stop_start"] = time_s
                return out

            # Fine adjustments
            if abs(left_err) > 0.015:
                out["wz"] = max(-0.8, min(0.8, left_err * 5.0))
                out["vx"] = 0.05
            elif abs(fwd_err) > 0.015:
                speed = 0.08 if fwd_err > 0 else -0.08
                out["vx"] = speed
                out["wz"] = max(-0.5, min(0.5, left_err * 3.0))
            else:
                out["vx"] = 0.05
                out["wz"] = max(-0.5, min(0.5, left_err * 3.0))

        # Stall detection
        if mem["last_ball_fwd"] is not None and dist > 0.2:
            if abs(dist - math.sqrt(mem["last_ball_fwd"]**2 + ball_left**2)) < 0.005:
                mem["approach_stall"] += 1
            else:
                mem["approach_stall"] = 0
        mem["last_ball_fwd"] = ball_fwd

        if mem["approach_stall"] > 25:
            mem["state"] = "search"
            mem["search_dir"] *= -1
            mem["approach_stall"] = 0

    elif state == "stop_before_kick":
        out["vx"] = 0.0
        out["wz"] = 0.0
        out["head_down"] = 0.0

        if mem["stop_start"] is None:
            mem["stop_start"] = time_s

        if time_s - mem["stop_start"] >= 0.6:
            mem["state"] = "kick"

    elif state == "kick":
        out["vx"] = 0.0
        out["wz"] = 0.0
        out["head_down"] = 0.0
        out["kick"] = mem.get("kick_side", "right")
        mem["state"] = "post_kick"
        mem["kick_time"] = time_s

    elif state == "post_kick":
        out["head_down"] = 0.3
        # After kick, check if ball moved enough; if not, try again
        if time_s - mem.get("kick_time", time_s) > 4.0:
            mem["state"] = "search"
            mem["search_started"] = time_s

    return out
