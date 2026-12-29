import math

def act(obs, mem):
    t = obs['time_s']

    if not mem:
        mem['search_dir'] = 1
        mem['search_t0'] = t
        mem['was_kicking'] = False
        mem['post_kick_until'] = 0.0
        mem['kick_foot'] = None
        mem['prekick_t0'] = None
        mem['close_t0'] = None

    if obs['kicking']:
        mem['was_kicking'] = True
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    if mem['was_kicking']:
        mem['was_kicking'] = False
        mem['post_kick_until'] = t + 2.5
        mem['kick_foot'] = None
        mem['prekick_t0'] = None
        mem['close_t0'] = None
        mem['search_t0'] = t

    if t < mem['post_kick_until']:
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.25, 'kick': None}

    bf = obs['ball_forward_m']
    bl = obs['ball_left_m']
    age = obs['ball_age_s']
    ball_known = bf is not None

    need_search = not ball_known
    if ball_known and age is not None:
        d_est = math.hypot(bf, bl)
        if age > 4.0 and d_est > 0.30:
            need_search = True

    if need_search:
        if t - mem['search_t0'] > 4.5:
            mem['search_dir'] *= -1
            mem['search_t0'] = t
        mem['close_t0'] = None
        return {'vx': 0.0, 'wz': 1.4 * mem['search_dir'],
                'head_down': 0.30, 'kick': None}

    dist = math.hypot(bf, bl)

    if mem['kick_foot'] is None and dist < 0.55:
        mem['kick_foot'] = 'left' if bl >= -0.05 else 'right'
    foot = mem['kick_foot'] or 'left'
    sign = 1.0 if foot == 'left' else -1.0

    target_bl = sign * 0.085
    target_bf = 0.080

    if foot == 'left':
        bl_kick_ok = 0.055 <= bl <= 0.115
    else:
        bl_kick_ok = -0.115 <= bl <= -0.055
    bf_kick_ok = 0.060 <= bf <= 0.100
    ball_still = obs['ball_speed_mps'] is None or obs['ball_speed_mps'] < 0.05
    position_fresh = age is not None and age <= 2.5

    in_kick_zone = bf_kick_ok and bl_kick_ok and ball_still and position_fresh

    if mem['prekick_t0'] is not None:
        elapsed = t - mem['prekick_t0']
        if obs['head_down'] <= 0.05 and elapsed >= 0.4:
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': foot}
        if elapsed > 3.0:
            mem['prekick_t0'] = None
        else:
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    if in_kick_zone:
        mem['prekick_t0'] = t
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    if dist < 0.22:
        if mem['close_t0'] is None:
            mem['close_t0'] = t
        if t - mem['close_t0'] > 9.0:
            mem['close_t0'] = None
            mem['kick_foot'] = None
            return {'vx': -0.3, 'wz': 0.0, 'head_down': 0.30, 'kick': None}
    else:
        mem['close_t0'] = None

    if dist > 0.5:
        hd = 0.20
    elif dist > 0.3:
        hd = 0.30
    elif dist > 0.20:
        hd = 0.40
    else:
        hd = 0.45

    bl_err = bl - target_bl

    if dist < 0.25 and age is not None and age > 2.0 and not obs['ball_visible']:
        return {'vx': -0.3, 'wz': 0.0, 'head_down': 0.35, 'kick': None}

    if dist > 0.20:
        bearing_err = math.atan2(bl_err, max(bf, 0.1))

        if abs(bearing_err) > 0.5 and dist > 0.3:
            wz = 1.4 if bearing_err > 0 else -1.4
            return {'vx': 0.0, 'wz': wz, 'head_down': hd, 'kick': None}

        if abs(bearing_err) < 0.08:
            wz = 0.0
        else:
            wz = max(-0.9, min(0.9, 2.5 * bearing_err))
        return {'vx': 0.3, 'wz': wz, 'head_down': hd, 'kick': None}

    if abs(bl_err) > 0.025:
        wz = 0.9 if bl_err > 0 else -0.9
        return {'vx': 0.0, 'wz': wz, 'head_down': hd, 'kick': None}

    bf_err = bf - target_bf
    if bf_err > 0.025:
        return {'vx': 0.3, 'wz': 0.0, 'head_down': hd, 'kick': None}
    if bf_err < -0.025:
        return {'vx': -0.3, 'wz': 0.0, 'head_down': hd, 'kick': None}

    return {'vx': 0.0, 'wz': 0.0, 'head_down': hd, 'kick': None}
