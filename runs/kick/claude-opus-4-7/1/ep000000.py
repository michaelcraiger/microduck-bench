import math

def act(obs, mem):
    t = obs['time_s']

    if 'init' not in mem:
        mem['init'] = True
        mem['search_dir'] = 1
        mem['search_switch_t'] = t
        mem['kick_foot'] = None
        mem['align_start_t'] = None
        mem['done'] = False

    if obs['kicking']:
        mem['done'] = True
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
    if mem['done']:
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    ball_known = obs['ball_forward_m'] is not None
    need_search = not ball_known
    if ball_known:
        age = obs['ball_age_s']
        d_known = math.hypot(obs['ball_forward_m'], obs['ball_left_m'])
        if age is not None and age > 3.5 and d_known > 0.20:
            need_search = True

    if need_search:
        if t - mem['search_switch_t'] > 5.0:
            mem['search_dir'] *= -1
            mem['search_switch_t'] = t
        return {'vx': 0.0, 'wz': 1.2 * mem['search_dir'],
                'head_down': 0.35, 'kick': None}

    bf = obs['ball_forward_m']
    bl = obs['ball_left_m']
    dist = math.hypot(bf, bl)
    bearing = math.atan2(bl, bf)

    # Approach
    if dist > 0.22 or bf < 0.04:
        wz = max(-1.4, min(1.4, 2.5 * bearing))
        if abs(bearing) < 0.2:
            vx = 0.3
        elif abs(bearing) < 0.5:
            vx = 0.18
        elif abs(bearing) < 1.0:
            vx = 0.06
        else:
            vx = 0.0
        if dist > 0.5:
            hd = 0.2
        elif dist > 0.3:
            hd = 0.35
        else:
            hd = 0.5
        return {'vx': vx, 'wz': wz, 'head_down': hd, 'kick': None}

    # Alignment
    if mem['kick_foot'] is None:
        mem['kick_foot'] = 'left' if bl >= -0.01 else 'right'
    foot = mem['kick_foot']

    FOOT_OFFSET = 0.040
    target_forward = 0.080
    sign = 1.0 if foot == 'left' else -1.0
    target_left = sign * (FOOT_OFFSET + 0.042)

    f_ok = 0.062 <= bf <= 0.098
    if foot == 'left':
        l_ok = 0.065 <= bl <= 0.100
    else:
        l_ok = -0.100 <= bl <= -0.065

    ball_still = (obs['ball_speed_mps'] is None) or (obs['ball_speed_mps'] < 0.04)

    if f_ok and l_ok and ball_still:
        if mem['align_start_t'] is None:
            mem['align_start_t'] = t
        if (t - mem['align_start_t']) >= 0.8:
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': foot}
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
    else:
        mem['align_start_t'] = None

    err_f = bf - target_forward
    err_l = bl - target_left

    if abs(err_l) > 0.015 and bf > 0.04:
        wz = max(-0.7, min(0.7, (err_l / bf) / 0.5))
        vx = 0.0
    elif err_f > 0.015:
        vx = 0.11
        if bf > 0.04:
            wz = max(-0.3, min(0.3, (err_l / bf)))
        else:
            wz = 0.0
    elif err_f < -0.020:
        vx = -0.08
        wz = 0.0
    else:
        vx = 0.0
        if bf > 0.04:
            wz = max(-0.4, min(0.4, (err_l / bf) / 0.6))
        else:
            wz = 0.0

    return {'vx': vx, 'wz': wz, 'head_down': 0.5, 'kick': None}
