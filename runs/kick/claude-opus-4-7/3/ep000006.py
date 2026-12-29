import math

def act(obs, mem):
    t = obs['time_s']

    if 'init' not in mem:
        mem['init'] = True
        mem['kick_foot'] = None

    if obs.get('kicking'):
        mem['kick_foot'] = None
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    bf = obs.get('ball_forward_m')
    bl = obs.get('ball_left_m')
    age = obs.get('ball_age_s')
    hd_curr = obs.get('head_down', 0.0)

    # Never seen ball: spin and look
    if bf is None:
        return {'vx': 0.0, 'wz': 1.4, 'head_down': 0.28, 'kick': None}

    dist = math.hypot(bf, bl)
    bearing = math.atan2(bl, bf) if dist > 1e-4 else 0.0

    # Odometry badly stale: stop and re-acquire
    if age is not None and age > 7.0:
        return {'vx': 0.0, 'wz': 1.1, 'head_down': 0.30, 'kick': None}

    # Ball behind: turn around
    if bf < -0.05:
        wz = 1.3 if bl >= 0 else -1.3
        return {'vx': 0.0, 'wz': wz, 'head_down': 0.30, 'kick': None}

    # KICK ZONE (slightly expanded vs. spec 0.06-0.10 / 0.02-0.065)
    in_kz_left  = (0.050 <= bf <= 0.115) and ( 0.015 <= bl <=  0.070)
    in_kz_right = (0.050 <= bf <= 0.115) and (-0.070 <= bl <= -0.015)

    if in_kz_left or in_kz_right:
        side = 'left' if in_kz_left else 'right'
        if hd_curr < 0.10:
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': side}
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    # Lock kicking foot when we commit to an approach
    if mem['kick_foot'] is None and dist < 0.30:
        mem['kick_foot'] = 'left' if bl >= -0.008 else 'right'
    elif mem['kick_foot'] is not None and dist > 0.50:
        mem['kick_foot'] = None
    foot = mem['kick_foot'] or ('left' if bl >= 0 else 'right')

    off_f = 0.085
    off_l = 0.040 if foot == 'left' else -0.040
    tx = bf - off_f
    ty = bl - off_l
    tbear = math.atan2(ty, tx) if (tx * tx + ty * ty) > 1e-4 else 0.0

    if dist > 0.40:
        # FAR: beeline
        head_down = 0.25 if dist > 0.55 else 0.33
        ab = abs(bearing)
        if ab > 0.7:
            vx, wz = 0.0, (1.4 if bearing > 0 else -1.4)
        elif ab > 0.3:
            vx, wz = 0.15, 2.0 * bearing
        else:
            vx, wz = 0.28, 1.5 * bearing
    elif dist > 0.22:
        # APPROACH: aim for the behind-ball offset point
        head_down = 0.42
        ab = abs(tbear)
        if ab > 0.5:
            vx, wz = 0.0, (1.0 if tbear > 0 else -1.0)
        elif ab > 0.25:
            vx, wz = 0.13, 1.7 * tbear
        else:
            vx, wz = 0.22, 1.3 * tbear
    else:
        # FINAL: head level, decisive steps, odometry only
        head_down = 0.0
        bf_err = bf - off_f
        bl_err = bl - off_l

        if abs(bl_err) > 0.035:
            # Realign laterally by rotating in place
            vx = 0.0
            wz = 1.0 if bl_err > 0 else -1.0
        elif bf > 0.125:
            # Step forward, slight steering
            vx = 0.18
            wz = max(-0.5, min(0.5, 3.5 * bl_err))
        elif bf < 0.025:
            # Overshot
            vx = -0.15
            wz = 0.0
        else:
            # In forward band; fine lateral or small forward nudge
            if abs(bl_err) > 0.012:
                vx = 0.0
                wz = 0.9 if bl_err > 0 else -0.9
            else:
                vx = 0.14
                wz = 0.0

    vx = max(-0.3, min(0.3, vx))
    wz = max(-1.5, min(1.5, wz))
    return {'vx': vx, 'wz': wz, 'head_down': head_down, 'kick': None}
