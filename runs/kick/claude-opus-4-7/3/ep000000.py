import math

def act(obs, mem):
    t = obs['time_s']

    if 'init' not in mem:
        mem['init'] = True
        mem['stop_counter'] = 0

    if obs.get('kicking'):
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    bf = obs.get('ball_forward_m')
    bl = obs.get('ball_left_m')
    age = obs.get('ball_age_s')

    # Never seen the ball: rotate in place, sweep head tilt
    if bf is None or bl is None:
        hd = 0.28 + 0.12 * math.sin(t * 1.2)
        return {'vx': 0.0, 'wz': 1.2, 'head_down': hd, 'kick': None}

    dist = math.hypot(bf, bl)

    # Haven't re-seen it in a while and odometry estimate is distant: stop and look
    if age is not None and age > 4.0 and dist > 0.3:
        return {'vx': 0.0, 'wz': 0.8, 'head_down': 0.3, 'kick': None}

    # In-zone check -> commit to kick
    kick_side = None
    if 0.055 <= bf <= 0.105:
        if 0.022 <= bl <= 0.062:
            kick_side = 'left'
        elif -0.062 <= bl <= -0.022:
            kick_side = 'right'

    if kick_side is not None:
        mem['stop_counter'] += 1
        hd_curr = obs.get('head_down', 0.0)
        if mem['stop_counter'] >= 3 and hd_curr < 0.1:
            mem['stop_counter'] = 0
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': kick_side}
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    mem['stop_counter'] = 0

    # Pick kicking foot by which side the ball is on
    prefer_left = bl >= 0.0
    offset_f = 0.08
    offset_l = 0.042 if prefer_left else -0.042

    # Aim point: where we want our trunk so ball ends up in kick zone
    tx = bf - offset_f
    ty = bl - offset_l
    target_dist = math.hypot(tx, ty)
    target_bearing = math.atan2(ty, tx) if target_dist > 0.005 else 0.0

    if dist > 0.5:
        head_down = 0.22
    elif dist > 0.3:
        head_down = 0.32
    elif dist > 0.15:
        head_down = 0.45
    else:
        head_down = 0.55

    abs_b = abs(target_bearing)

    if target_dist > 0.20:
        if abs_b > 0.6:
            wz = 1.2 if target_bearing > 0 else -1.2
            vx = 0.0
        elif abs_b > 0.3:
            wz = 2.5 * target_bearing
            vx = 0.15
        else:
            wz = 2.0 * target_bearing
            vx = 0.27
    elif target_dist > 0.08:
        if abs_b > 0.5:
            wz = 1.5 * target_bearing
            vx = 0.04
        elif abs_b > 0.25:
            wz = 2.0 * target_bearing
            vx = 0.12
        else:
            wz = 2.0 * target_bearing
            vx = 0.18
    else:
        # Fine tune directly against kick-zone target
        bl_err = bl - offset_l
        bf_err = bf - offset_f
        if bf > 0.12:
            vx = 0.1
            wz = 3.0 * bl_err
        elif bf < 0.03:
            vx = -0.1
            wz = 0.0
        else:
            if abs(bl_err) > 0.018:
                wz = 4.0 * bl_err
                vx = 0.04 if bf > offset_f + 0.015 else 0.0
            else:
                if bf_err > 0.015:
                    vx = 0.06
                elif bf_err < -0.015:
                    vx = -0.06
                else:
                    vx = 0.0
                wz = 2.0 * bl_err

    vx = max(-0.25, min(0.25, vx))
    wz = max(-1.3, min(1.3, wz))

    return {'vx': vx, 'wz': wz, 'head_down': head_down, 'kick': None}
