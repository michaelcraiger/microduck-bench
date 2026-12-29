import math

def act(obs, mem):
    t = obs['time_s']

    if not mem:
        mem['sdir'] = 1
        mem['st0'] = t
        mem['was_kicking'] = False
        mem['pk_until'] = 0.0
        mem['foot'] = None
        mem['pre_t0'] = None
        mem['close_t0'] = None

    if obs['kicking']:
        mem['was_kicking'] = True
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    if mem['was_kicking']:
        mem['was_kicking'] = False
        mem['pk_until'] = t + 1.5
        mem['foot'] = None
        mem['pre_t0'] = None
        mem['close_t0'] = None
        mem['st0'] = t

    if t < mem['pk_until']:
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.25, 'kick': None}

    bf = obs['ball_forward_m']
    bl = obs['ball_left_m']
    age = obs['ball_age_s']
    ball_known = bf is not None

    need_search = False
    if not ball_known:
        need_search = True
    else:
        if bf < 0.02 and (age is None or age > 1.5):
            need_search = True
        elif age is not None and age > 7.0:
            need_search = True
        elif mem['close_t0'] is not None and (t - mem['close_t0']) > 15.0:
            need_search = True

    if need_search:
        mem['close_t0'] = None
        mem['foot'] = None
        if t - mem['st0'] > 5.0:
            mem['sdir'] *= -1
            mem['st0'] = t
        return {'vx': 0.0, 'wz': 1.4 * mem['sdir'],
                'head_down': 0.30, 'kick': None}

    dist = math.hypot(bf, bl)

    if dist < 0.30:
        if mem['close_t0'] is None:
            mem['close_t0'] = t
    else:
        mem['close_t0'] = None

    if mem['foot'] is None:
        mem['foot'] = 'left' if bl >= 0.0 else 'right'
    foot = mem['foot']
    sign = 1.0 if foot == 'left' else -1.0

    target_bl = sign * 0.085
    target_bf = 0.080

    if foot == 'left':
        bl_zone = 0.055 <= bl <= 0.115
    else:
        bl_zone = -0.115 <= bl <= -0.055
    bf_zone = 0.055 <= bf <= 0.105
    ball_still = obs['ball_speed_mps'] is None or obs['ball_speed_mps'] < 0.05
    pos_fresh = age is not None and age <= 3.0

    in_zone = bf_zone and bl_zone and ball_still and pos_fresh

    if mem['pre_t0'] is not None:
        elapsed = t - mem['pre_t0']
        if obs['head_down'] <= 0.06 and elapsed >= 0.4:
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': foot}
        if elapsed > 3.0:
            mem['pre_t0'] = None
        else:
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    if in_zone:
        mem['pre_t0'] = t
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    if dist > 0.5:
        hd = 0.20
    elif dist > 0.3:
        hd = 0.32
    elif dist > 0.20:
        hd = 0.48
    else:
        hd = 0.55

    if dist > 0.22:
        bl_err = bl - target_bl
        bearing_err = math.atan2(bl_err, max(bf, 0.1))

        if abs(bearing_err) > 0.5 and dist > 0.30:
            wz = 1.4 if bearing_err > 0 else -1.4
            return {'vx': 0.0, 'wz': wz, 'head_down': hd, 'kick': None}

        if abs(bearing_err) < 0.08:
            wz = 0.0
        else:
            wz = max(-0.9, min(0.9, 2.5 * bearing_err))

        return {'vx': 0.3, 'wz': wz, 'head_down': hd, 'kick': None}

    bl_err = bl - target_bl

    if bf < 0.050:
        wz_turn = 0.9 if bl >= 0 else -0.9
        return {'vx': 0.0, 'wz': wz_turn, 'head_down': hd, 'kick': None}

    if abs(bl_err) > 0.025:
        wz = 0.7 if bl_err > 0 else -0.7
        vx_fwd = 0.3 if bf > 0.14 else 0.0
        return {'vx': vx_fwd, 'wz': wz, 'head_down': hd, 'kick': None}

    if bf > target_bf + 0.015:
        return {'vx': 0.3, 'wz': 0.0, 'head_down': hd, 'kick': None}

    return {'vx': 0.0, 'wz': 0.0, 'head_down': hd, 'kick': None}
