import math

def act(obs, mem):
    t = obs['time_s']

    if 'init' not in mem:
        mem['init'] = True
        mem['kick_done_t'] = None
        mem['kicking_prev'] = False
        mem['foot'] = None

    kicking = obs.get('kicking', False)
    visible = obs.get('ball_visible', False)
    bf = obs.get('ball_forward_m')
    bl = obs.get('ball_left_m')
    age = obs.get('ball_age_s')
    hd_curr = obs.get('head_down', 0.0)
    ball_speed = obs.get('ball_speed_mps')

    if kicking:
        mem['kicking_prev'] = True
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    if mem['kicking_prev']:
        mem['kicking_prev'] = False
        mem['kick_done_t'] = t
        mem['foot'] = None

    # Post-kick: spin-search (ball may have rolled anywhere)
    if mem['kick_done_t'] is not None:
        post_t = t - mem['kick_done_t']
        if visible:
            mem['kick_done_t'] = None
        elif post_t < 10.0:
            hd = 0.28 + 0.15 * math.sin(t * 1.3)
            return {'vx': 0.0, 'wz': 1.3, 'head_down': max(0.0, min(0.6, hd)), 'kick': None}
        else:
            mem['kick_done_t'] = None

    # Never seen the ball: spin and sweep head
    if bf is None:
        hd = 0.28 + 0.12 * math.sin(t * 1.2)
        return {'vx': 0.0, 'wz': 1.4, 'head_down': max(0.0, min(0.6, hd)), 'kick': None}

    dist = math.hypot(bf, bl)
    bearing = math.atan2(bl, bf) if dist > 1e-4 else 0.0

    # Stale odometry while far: spin to reacquire
    if age is not None and age > 5.0 and dist > 0.25:
        hd = 0.28 + 0.15 * math.sin(t * 1.3)
        wz = 1.3 if bl >= 0 else -1.3
        return {'vx': 0.0, 'wz': wz, 'head_down': max(0.0, min(0.6, hd)), 'kick': None}

    # Been blind at close range for too long - probably bumped it. Search.
    if age is not None and age > 10.0 and dist < 0.25:
        mem['foot'] = None
        hd = 0.30 + 0.15 * math.sin(t * 1.3)
        return {'vx': 0.0, 'wz': 1.3, 'head_down': max(0.0, min(0.6, hd)), 'kick': None}

    # Ball behind us
    if bf < -0.05:
        wz = 1.4 if bl >= 0 else -1.4
        return {'vx': 0.0, 'wz': wz, 'head_down': 0.30, 'kick': None}

    # KICK ZONE - matches spec (ball must be still)
    in_kz_left  = (0.055 <= bf <= 0.105) and ( 0.020 <= bl <=  0.065)
    in_kz_right = (0.055 <= bf <= 0.105) and (-0.065 <= bl <= -0.020)

    if in_kz_left or in_kz_right:
        side = 'left' if in_kz_left else 'right'
        if ball_speed is not None and ball_speed > 0.06:
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
        if hd_curr < 0.08:
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': side}
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    # Lock kicking foot once close (avoid left/right flapping near bl=0)
    if mem['foot'] is None and dist < 0.32:
        mem['foot'] = 'left' if bl >= -0.005 else 'right'
    elif mem['foot'] is not None and dist > 0.55:
        mem['foot'] = None
    foot = mem['foot'] or ('left' if bl >= -0.005 else 'right')

    # Target center of kick zone
    tgt_bf = 0.080
    tgt_bl = 0.040 if foot == 'left' else -0.040
    bf_err = bf - tgt_bf
    bl_err = bl - tgt_bl
    tbear = math.atan2(bl_err, bf_err) if (bf_err*bf_err + bl_err*bl_err) > 1e-5 else 0.0

    # Head tilt chosen to keep ball on-camera as long as possible
    if dist > 0.60:
        head_down = 0.18
    elif dist > 0.45:
        head_down = 0.32
    elif dist > 0.30:
        head_down = 0.45
    elif dist > 0.20:
        head_down = 0.55
    else:
        head_down = 0.0

    if dist > 0.40:
        ab = abs(bearing)
        if ab > 0.7:
            vx, wz = 0.0, max(-1.5, min(1.5, 2.2 * bearing))
        elif ab > 0.3:
            vx, wz = 0.16, 2.0 * bearing
        else:
            vx, wz = 0.28, 1.4 * bearing
    elif dist > 0.26:
        ab = abs(tbear)
        if ab > 0.6:
            vx, wz = 0.0, max(-1.2, min(1.2, 1.6 * tbear))
        elif ab > 0.3:
            vx, wz = 0.12, 1.7 * tbear
        else:
            vx, wz = 0.20, 1.3 * tbear
    elif dist > 0.20:
        ab = abs(tbear)
        if ab > 0.4:
            vx, wz = 0.0, (0.8 if tbear > 0 else -0.8)
        else:
            vx, wz = 0.12, 1.1 * tbear
    else:
        # Final blind approach by odometry
        if abs(bl_err) > 0.028:
            vx = 0.0
            wz = 0.7 if bl_err > 0 else -0.7
        elif bf > 0.108:
            vx = 0.11
            wz = max(-0.4, min(0.4, 2.0 * bl_err))
        elif bf < 0.052:
            vx = -0.10
            wz = 0.0
        elif abs(bl_err) > 0.012:
            vx = 0.0
            wz = 0.4 if bl_err > 0 else -0.4
        else:
            vx = 0.08
            wz = 0.0

    vx = max(-0.3, min(0.3, vx))
    wz = max(-1.5, min(1.5, wz))
    return {'vx': vx, 'wz': wz, 'head_down': max(0.0, min(0.6, head_down)), 'kick': None}
