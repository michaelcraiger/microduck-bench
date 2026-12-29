import math

def act(obs, mem):
    t = obs['time_s']

    if 'init' not in mem:
        mem['init'] = True
        mem['search_dir'] = 1
        mem['search_t0'] = t
        mem['kick_foot'] = None
        mem['close_t0'] = None
        mem['align_attempts'] = 0
        mem['prekick_t'] = None
        mem['just_kicked'] = False

    if obs['kicking']:
        mem['just_kicked'] = True
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    if mem['just_kicked']:
        mem['just_kicked'] = False
        mem['kick_foot'] = None
        mem['close_t0'] = None
        mem['align_attempts'] = 0
        mem['prekick_t'] = None
        mem['search_t0'] = t

    bf = obs['ball_forward_m']
    bl = obs['ball_left_m']
    age = obs['ball_age_s']
    ball_known = bf is not None

    search = not ball_known
    if ball_known and age is not None and age > 4.0 and math.hypot(bf, bl) > 0.22:
        search = True

    if search:
        if t - mem['search_t0'] > 5.0:
            mem['search_dir'] *= -1
            mem['search_t0'] = t
        return {'vx': 0.0, 'wz': 1.3 * mem['search_dir'],
                'head_down': 0.25, 'kick': None}

    dist = math.hypot(bf, bl)
    bearing = math.atan2(bl, bf)

    if mem['kick_foot'] is None and dist < 0.65:
        mem['kick_foot'] = 'left' if bl >= -0.02 else 'right'
    foot = mem['kick_foot'] or 'left'
    sign = 1 if foot == 'left' else -1

    if foot == 'left':
        bl_ok = 0.06 <= bl <= 0.105
    else:
        bl_ok = -0.105 <= bl <= -0.06
    bf_ok = 0.06 <= bf <= 0.10
    ball_still = (obs['ball_speed_mps'] is None) or (obs['ball_speed_mps'] < 0.05)

    if bf_ok and bl_ok and ball_still:
        if obs['head_down'] < 0.08:
            if mem['prekick_t'] is None:
                mem['prekick_t'] = t
            if t - mem['prekick_t'] >= 0.2:
                return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': foot}
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
    else:
        mem['prekick_t'] = None

    if dist > 0.18:
        mem['close_t0'] = None
        side_off = 0.075
        ratio = max(-0.99, min(0.99, sign * side_off / max(dist, 0.08)))
        desired_bearing = math.asin(ratio)
        err = bearing - desired_bearing
        if abs(err) > 0.22:
            return {'vx': 0.0, 'wz': 1.3 if err > 0 else -1.3,
                    'head_down': 0.25, 'kick': None}
        hd = 0.2 if dist > 0.45 else (0.3 if dist > 0.3 else 0.4)
        return {'vx': 0.3, 'wz': 0.0, 'head_down': hd, 'kick': None}

    if mem['close_t0'] is None:
        mem['close_t0'] = t

    if t - mem['close_t0'] > 9.0:
        mem['close_t0'] = None
        mem['align_attempts'] += 1
        if mem['align_attempts'] >= 2:
            mem['kick_foot'] = 'right' if foot == 'left' else 'left'
            mem['align_attempts'] = 0
        return {'vx': -0.3, 'wz': 0.0, 'head_down': 0.3, 'kick': None}

    bl_target = sign * 0.08
    bf_target = 0.08
    err_l = bl - bl_target
    err_f = bf - bf_target

    if abs(err_l) > 0.022:
        if err_l > 0:
            return {'vx': 0.0, 'wz': 1.0, 'head_down': 0.45, 'kick': None}
        else:
            return {'vx': 0.0, 'wz': -1.0, 'head_down': 0.45, 'kick': None}

    if err_f > 0.02:
        return {'vx': 0.3, 'wz': 0.0, 'head_down': 0.45, 'kick': None}
    if err_f < -0.025:
        return {'vx': -0.3, 'wz': 0.0, 'head_down': 0.45, 'kick': None}

    if 0.045 <= bf <= 0.115 and sign * bl >= 0.03 and ball_still:
        if obs['head_down'] < 0.08:
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': foot}
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
