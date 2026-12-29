import math

def act(obs, mem):
    t = obs['time_s']

    if 'init' not in mem:
        mem['init'] = True
        mem['kick_done_t'] = None
        mem['kicking_prev'] = False

    kicking = obs.get('kicking', False)
    if kicking:
        mem['kicking_prev'] = True
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
    elif mem['kicking_prev']:
        mem['kicking_prev'] = False
        mem['kick_done_t'] = t

    bf = obs.get('ball_forward_m')
    bl = obs.get('ball_left_m')
    age = obs.get('ball_age_s')
    hd_curr = obs.get('head_down', 0.0)
    visible = obs.get('ball_visible', False)

    if mem['kick_done_t'] is not None:
        if visible:
            mem['kick_done_t'] = None
        else:
            post_t = t - mem['kick_done_t']
            if post_t < 0.8:
                return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.26, 'kick': None}
            elif post_t < 6.0:
                hd = 0.15 + 0.30 * (0.5 + 0.5 * math.sin(t * 2.0))
                return {'vx': 0.0, 'wz': 1.3, 'head_down': hd, 'kick': None}
            else:
                mem['kick_done_t'] = None

    if bf is None:
        hd = 0.15 + 0.30 * (0.5 + 0.5 * math.sin(t * 2.0))
        return {'vx': 0.0, 'wz': 1.4, 'head_down': hd, 'kick': None}

    dist = math.hypot(bf, bl)
    bearing = math.atan2(bl, bf) if dist > 1e-4 else 0.0

    if age is not None and age > 3.5:
        hd = 0.15 + 0.30 * (0.5 + 0.5 * math.sin(t * 2.0))
        wz = 1.4 if bl >= 0 else -1.4
        return {'vx': 0.0, 'wz': wz, 'head_down': hd, 'kick': None}

    if bf < -0.03:
        wz = 1.4 if bl >= 0 else -1.4
        return {'vx': 0.0, 'wz': wz, 'head_down': 0.25, 'kick': None}

    in_kz_left = (0.060 <= bf <= 0.100) and (0.035 <= bl <= 0.080)
    in_kz_right = (0.060 <= bf <= 0.100) and (-0.080 <= bl <= -0.035)

    if in_kz_left or in_kz_right:
        side = 'left' if in_kz_left else 'right'
        if hd_curr < 0.08:
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': side}
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    foot = 'left' if bl >= -0.005 else 'right'
    off_f = 0.078
    off_l = 0.055 if foot == 'left' else -0.055
    tx = bf - off_f
    ty = bl - off_l
    tbear = math.atan2(ty, tx) if (tx * tx + ty * ty) > 1e-6 else 0.0

    if dist > 0.45:
        head_down = 0.20 if dist > 0.65 else 0.28
        ab = abs(bearing)
        if ab > 0.7:
            vx, wz = 0.0, max(-1.5, min(1.5, 2.5 * bearing))
        elif ab > 0.3:
            vx, wz = 0.16, 2.2 * bearing
        else:
            vx, wz = 0.28, 1.5 * bearing
    elif dist > 0.22:
        head_down = 0.40
        ab = abs(tbear)
        if ab > 0.5:
            vx, wz = 0.0, max(-1.2, min(1.2, 1.8 * tbear))
        elif ab > 0.25:
            vx, wz = 0.15, 1.8 * tbear
        else:
            vx, wz = 0.22, 1.4 * tbear
    else:
        head_down = 0.0
        bf_err = bf - off_f
        bl_err = bl - off_l

        if abs(bl_err) > 0.035:
            vx = 0.0
            wz = 1.0 if bl_err > 0 else -1.0
        elif bf > 0.105:
            vx = 0.14
            wz = max(-0.5, min(0.5, 3.0 * bl_err))
        elif bf < 0.055:
            vx = -0.13
            wz = 0.0
        elif abs(bl_err) > 0.015:
            vx = 0.0
            wz = 0.6 if bl_err > 0 else -0.6
        else:
            vx = 0.13 if bf < off_f - 0.005 else 0.0
            wz = 0.0

    vx = max(-0.3, min(0.3, vx))
    wz = max(-1.5, min(1.5, wz))
    return {'vx': vx, 'wz': wz, 'head_down': head_down, 'kick': None}
