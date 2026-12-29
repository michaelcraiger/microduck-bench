import math

def act(obs, mem):
    t = obs['time_s']

    if not mem:
        mem['search_dir'] = 1
        mem['search_t0'] = t
        mem['was_kicking'] = False
        mem['post_kick_until'] = 0.0
        mem['close_t0'] = None
        mem['backup_until'] = 0.0

    if obs['kicking']:
        mem['was_kicking'] = True
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    if mem['was_kicking']:
        mem['was_kicking'] = False
        mem['post_kick_until'] = t + 1.5
        mem['close_t0'] = None
        mem['search_t0'] = t

    if t < mem['post_kick_until']:
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.25, 'kick': None}

    if t < mem['backup_until']:
        return {'vx': -0.3, 'wz': 0.0, 'head_down': 0.30, 'kick': None}

    bf = obs['ball_forward_m']
    bl = obs['ball_left_m']
    age = obs['ball_age_s']
    ball_known = bf is not None

    need_search = not ball_known
    if ball_known and age is not None and age > 8.0 and math.hypot(bf, bl) > 0.35:
        need_search = True

    if need_search:
        if t - mem['search_t0'] > 6.0:
            mem['search_dir'] *= -1
            mem['search_t0'] = t
        return {'vx': 0.0, 'wz': 1.3 * mem['search_dir'],
                'head_down': 0.30, 'kick': None}

    dist = math.hypot(bf, bl)

    if dist < 0.30:
        if mem['close_t0'] is None:
            mem['close_t0'] = t
    else:
        mem['close_t0'] = None

    if mem['close_t0'] is not None and t - mem['close_t0'] > 14.0:
        mem['backup_until'] = t + 2.5
        mem['close_t0'] = None
        return {'vx': -0.3, 'wz': 0.0, 'head_down': 0.30, 'kick': None}

    foot = 'left'
    BL_MIN, BL_MAX = 0.025, 0.075
    BF_MIN, BF_MAX = 0.060, 0.100
    target_bl = 0.050

    bf_in = BF_MIN <= bf <= BF_MAX
    bl_in = BL_MIN <= bl <= BL_MAX
    ball_still = obs['ball_speed_mps'] is None or obs['ball_speed_mps'] < 0.05

    if bf_in and bl_in and ball_still:
        if obs['head_down'] <= 0.08:
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': foot}
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    if dist > 0.28:
        aim_bearing = math.atan2(bl - target_bl, max(bf, 0.05))
        if abs(aim_bearing) > 0.25:
            return {'vx': 0.0,
                    'wz': 1.5 if aim_bearing > 0 else -1.5,
                    'head_down': 0.30, 'kick': None}
        if aim_bearing > 0.10:
            wz = 0.9
        elif aim_bearing < -0.10:
            wz = -0.9
        else:
            wz = 0.0
        hd = 0.20 if dist > 0.5 else 0.30
        return {'vx': 0.3, 'wz': wz, 'head_down': hd, 'kick': None}

    if bf < BF_MIN:
        return {'vx': -0.3, 'wz': 0.0, 'head_down': 0.35, 'kick': None}

    if bl > BL_MAX:
        wz = 1.3 if (bl - BL_MAX) > 0.05 else 1.0
        return {'vx': 0.0, 'wz': wz, 'head_down': 0.35, 'kick': None}
    if bl < BL_MIN:
        wz = -1.3 if (BL_MIN - bl) > 0.05 else -1.0
        return {'vx': 0.0, 'wz': wz, 'head_down': 0.35, 'kick': None}

    if bf > BF_MAX:
        return {'vx': 0.3, 'wz': 0.0, 'head_down': 0.40, 'kick': None}

    return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
