import math

def act(obs, mem):
    t = obs['time_s']

    if 'init' not in mem:
        mem['init'] = True
        mem['foot'] = None
        mem['kicking_prev'] = False
        mem['last_kick_t'] = -100.0
        mem['settle'] = 0
        mem['pos_hist'] = []
        mem['escape_t'] = -100.0
        mem['escape_dir'] = 1

    bf = obs.get('ball_forward_m')
    bl = obs.get('ball_left_m')
    age = obs.get('ball_age_s')
    hd = obs.get('head_down', 0.0)
    kicking = obs.get('kicking', False)
    x = obs.get('x_m', 0.0)
    y = obs.get('y_m', 0.0)

    if kicking:
        mem['kicking_prev'] = True
        mem['settle'] = 0
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    if mem['kicking_prev']:
        mem['kicking_prev'] = False
        mem['last_kick_t'] = t
        mem['foot'] = None
        mem['settle'] = 0
        mem['pos_hist'] = []

    # Position history for stuck detection
    mem['pos_hist'].append((t, x, y))
    mem['pos_hist'] = [p for p in mem['pos_hist'] if t - p[0] <= 2.5]
    stuck = False
    if len(mem['pos_hist']) >= 10:
        px, py = mem['pos_hist'][0][1], mem['pos_hist'][0][2]
        if math.hypot(x - px, y - py) < 0.04:
            stuck = True

    time_since_kick = t - mem['last_kick_t']

    # Short post-kick pause so ball can travel / for odometry to settle
    if time_since_kick < 0.8:
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.28, 'kick': None}

    # Never seen the ball
    if bf is None:
        hd_cmd = 0.25 + 0.15 * math.sin(t * 1.3)
        return {'vx': 0.0, 'wz': 1.4, 'head_down': max(0.0, min(0.45, hd_cmd)), 'kick': None}

    dist = math.hypot(bf, bl)
    bearing = math.atan2(bl, bf) if dist > 1e-4 else 0.0

    # Stale while far: spin and sweep
    if age is not None and age > 4.5 and dist > 0.22:
        hd_cmd = 0.25 + 0.15 * math.sin(t * 1.3)
        wz = 1.3 if bl >= 0 else -1.3
        return {'vx': 0.0, 'wz': wz, 'head_down': max(0.0, min(0.45, hd_cmd)), 'kick': None}

    # Stale while supposedly close: probably bumped; re-acquire
    if age is not None and age > 7.0:
        mem['foot'] = None
        hd_cmd = 0.25 + 0.15 * math.sin(t * 1.3)
        return {'vx': 0.0, 'wz': 1.3, 'head_down': max(0.0, min(0.45, hd_cmd)), 'kick': None}

    # Ball behind
    if bf < -0.05:
        mem['foot'] = None
        wz = 1.4 if bl >= 0 else -1.4
        return {'vx': 0.0, 'wz': wz, 'head_down': 0.30, 'kick': None}

    # STRICT kick zone (slightly inside spec)
    kick_side = None
    if 0.062 <= bf <= 0.098:
        if 0.028 <= bl <= 0.060:
            kick_side = 'left'
        elif -0.060 <= bl <= -0.028:
            kick_side = 'right'

    if kick_side is not None:
        mem['settle'] += 1
        if hd < 0.08 and mem['settle'] >= 2:
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': kick_side}
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
    else:
        mem['settle'] = 0

    # Stuck escape: back up and turn, then re-approach
    if stuck and time_since_kick > 1.5:
        mem['foot'] = None
        mem['pos_hist'] = []
        mem['escape_t'] = t
        mem['escape_dir'] = -mem['escape_dir']
    if t - mem['escape_t'] < 1.6:
        return {'vx': -0.22, 'wz': 1.1 * mem['escape_dir'], 'head_down': 0.30, 'kick': None}

    # Lock kicking foot once close
    if mem['foot'] is None and dist < 0.30:
        mem['foot'] = 'left' if bl >= -0.010 else 'right'
    elif mem['foot'] is not None and dist > 0.55:
        mem['foot'] = None
    foot = mem['foot'] or ('left' if bl >= -0.010 else 'right')

    tgt_f = 0.078
    tgt_l = 0.044 if foot == 'left' else -0.044
    bf_err = bf - tgt_f
    bl_err = bl - tgt_l
    tbear = math.atan2(bl_err, bf_err) if (bf_err*bf_err + bl_err*bl_err) > 1e-5 else 0.0

    if dist > 0.50:
        head_down = 0.22
        ab = abs(bearing)
        if ab > 0.6:
            vx, wz = 0.0, max(-1.5, min(1.5, 2.3 * bearing))
        elif ab > 0.25:
            vx, wz = 0.20, 1.8 * bearing
        else:
            vx, wz = 0.30, 1.4 * bearing
    elif dist > 0.32:
        head_down = 0.35
        ab = abs(tbear)
        if ab > 0.55:
            vx, wz = 0.0, max(-1.2, min(1.2, 1.5 * tbear))
        elif ab > 0.3:
            vx, wz = 0.18, 1.7 * tbear
        else:
            vx, wz = 0.25, 1.3 * tbear
    elif dist > 0.22:
        head_down = 0.42
        ab = abs(tbear)
        if ab > 0.5:
            vx, wz = 0.0, (0.9 if tbear > 0 else -0.9)
        elif ab > 0.25:
            vx, wz = 0.16, 1.4 * tbear
        else:
            vx, wz = 0.20, 1.1 * tbear
    else:
        # Final blind-ish approach, head level, by odometry
        head_down = 0.0
        if abs(bl_err) > 0.035:
            vx = 0.0
            wz = 1.0 if bl_err > 0 else -1.0
        elif bf > 0.105:
            vx = 0.16
            wz = max(-0.4, min(0.4, 2.0 * bl_err))
        elif bf < 0.055:
            vx = -0.15
            wz = 0.0
        elif abs(bl_err) > 0.014:
            vx = 0.0
            wz = 0.5 if bl_err > 0 else -0.5
        else:
            vx = 0.15
            wz = 0.0

    vx = max(-0.3, min(0.3, vx))
    wz = max(-1.5, min(1.5, wz))
    return {'vx': vx, 'wz': wz, 'head_down': max(0.0, min(0.45, head_down)), 'kick': None}
