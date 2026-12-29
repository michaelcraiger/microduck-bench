import math

def act(obs, mem):
    t = obs['time_s']

    if not mem:
        mem['sdir'] = 1
        mem['stime'] = t
        mem['was_kicking'] = False
        mem['pk_until'] = 0.0
        mem['foot'] = None
        mem['stop_t0'] = None
        mem['close_t0'] = None
        mem['backup_until'] = 0.0

    if obs['kicking']:
        mem['was_kicking'] = True
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    if mem['was_kicking']:
        mem['was_kicking'] = False
        mem['pk_until'] = t + 1.5
        mem['foot'] = None
        mem['stop_t0'] = None
        mem['close_t0'] = None
        mem['stime'] = t

    if t < mem['pk_until']:
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.20, 'kick': None}

    if t < mem['backup_until']:
        return {'vx': -0.3, 'wz': 0.0, 'head_down': 0.30, 'kick': None}

    bf = obs['ball_forward_m']
    bl = obs['ball_left_m']
    age = obs['ball_age_s']
    have_pos = bf is not None

    need_search = False
    if not have_pos:
        need_search = True
    elif age is not None:
        if age > 12.0:
            need_search = True
        elif bf < -0.22:
            need_search = True

    if need_search:
        mem['stop_t0'] = None
        mem['close_t0'] = None
        mem['foot'] = None
        if t - mem['stime'] > 4.0:
            mem['sdir'] *= -1
            mem['stime'] = t
        return {'vx': 0.0, 'wz': 1.3 * mem['sdir'],
                'head_down': 0.25, 'kick': None}

    dist = math.hypot(bf, bl)

    if mem['foot'] is None and dist < 0.55:
        mem['foot'] = 'left' if bl >= 0.0 else 'right'
    foot = mem['foot'] if mem['foot'] else 'left'
    sign = 1.0 if foot == 'left' else -1.0

    target_bf = 0.080
    target_bl = sign * 0.085

    bf_zone = 0.058 <= bf <= 0.102
    if foot == 'left':
        bl_zone = 0.058 <= bl <= 0.115
    else:
        bl_zone = -0.115 <= bl <= -0.058

    ball_still = obs['ball_speed_mps'] is None or obs['ball_speed_mps'] < 0.05

    if dist < 0.22:
        if mem['close_t0'] is None:
            mem['close_t0'] = t
        if t - mem['close_t0'] > 9.0:
            mem['backup_until'] = t + 2.0
            mem['close_t0'] = None
            mem['stop_t0'] = None
            mem['foot'] = None
            return {'vx': -0.3, 'wz': 0.0, 'head_down': 0.30, 'kick': None}
    else:
        mem['close_t0'] = None

    if dist > 0.55:
        hd = 0.15
    elif dist > 0.35:
        hd = 0.25
    elif dist > 0.20:
        hd = 0.40
    else:
        hd = 0.48

    in_zone = bf_zone and bl_zone and ball_still

    if in_zone:
        if mem['stop_t0'] is None:
            mem['stop_t0'] = t
        elapsed = t - mem['stop_t0']
        if obs['head_down'] <= 0.06 and elapsed >= 0.8:
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': foot}
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
    else:
        mem['stop_t0'] = None

    if dist > 0.28:
        offset = 0.075
        aim_bl = bl - sign * offset
        aim_bf = bf
        bearing = math.atan2(aim_bl, max(aim_bf, 0.05))

        if abs(bearing) > 0.7:
            wz = 1.3 if bearing > 0 else -1.3
            return {'vx': 0.0, 'wz': wz, 'head_down': hd, 'kick': None}

        if dist > 0.50:
            vx = 0.3
        elif dist > 0.35:
            vx = 0.25
        else:
            vx = 0.20

        wz = max(-0.9, min(0.9, 2.0 * bearing))
        if abs(bearing) > 0.4:
            vx *= 0.6
        return {'vx': vx, 'wz': wz, 'head_down': hd, 'kick': None}

    err_bl = bl - target_bl
    err_bf = bf - target_bf

    if bf < 0.03:
        return {'vx': -0.2, 'wz': 0.0, 'head_down': hd, 'kick': None}

    if abs(err_bl) > 0.03:
        wz = 0.6 if err_bl > 0 else -0.6
        vx = 0.08 if err_bf > 0.03 else 0.0
        return {'vx': vx, 'wz': wz, 'head_down': hd, 'kick': None}

    if err_bf > 0.025:
        return {'vx': 0.15, 'wz': 0.0, 'head_down': hd, 'kick': None}
    if err_bf < -0.025:
        return {'vx': -0.12, 'wz': 0.0, 'head_down': hd, 'kick': None}

    return {'vx': 0.0, 'wz': 0.0, 'head_down': hd, 'kick': None}
