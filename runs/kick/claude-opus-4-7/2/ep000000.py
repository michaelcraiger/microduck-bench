import math

def act(obs, mem):
    t = obs['time_s']
    x_m = obs.get('x_m', 0.0)
    y_m = obs.get('y_m', 0.0)
    yaw = obs.get('yaw_rad', 0.0)

    def clamp(v, lo, hi):
        return lo if v < lo else (hi if v > hi else v)

    def ball_world(bf, bl):
        c, s = math.cos(yaw), math.sin(yaw)
        return (x_m + bf * c - bl * s, y_m + bf * s + bl * c)

    if 'phase' not in mem:
        mem['phase'] = 'search'
        mem['foot'] = None
        mem['kick_fired'] = False
        mem['post_kick_t'] = None
        mem['search_sign'] = 1
        mem['search_start_t'] = t
        mem['zone_count'] = 0
        mem['abort_count'] = 0
        mem['align_start_t'] = None
        mem['prekick_bw'] = None
        mem['done'] = False
        mem['retries'] = 0

    # During kick: stand (not listened to anyway)
    if obs.get('kicking'):
        mem['kick_fired'] = True
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    if mem['done']:
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    if mem['kick_fired']:
        mem['kick_fired'] = False
        mem['post_kick_t'] = t
        mem['phase'] = 'evaluate'

    bf = obs.get('ball_forward_m')
    bl = obs.get('ball_left_m')
    bage = obs.get('ball_age_s')
    has_pos = bf is not None and bl is not None
    fresh = has_pos and (bage is None or bage < 10.0)

    # EVALUATE: did the kick work?
    if mem['phase'] == 'evaluate':
        moved = False
        if has_pos and mem['prekick_bw'] is not None:
            bwx, bwy = ball_world(bf, bl)
            disp = math.hypot(bwx - mem['prekick_bw'][0], bwy - mem['prekick_bw'][1])
            if disp > 0.30:
                moved = True
        bs = obs.get('ball_speed_mps')
        if bs is not None and bs > 0.25:
            moved = True
        if moved:
            mem['done'] = True
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
        if mem['post_kick_t'] is not None and (t - mem['post_kick_t']) < 2.0:
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.1, 'kick': None}
        # Retry
        mem['phase'] = 'search'
        mem['foot'] = None
        mem['zone_count'] = 0
        mem['search_start_t'] = t
        mem['prekick_bw'] = None
        mem['align_start_t'] = None
        mem['retries'] += 1

    # SEARCH: spin, sweep head
    if mem['phase'] == 'search':
        if fresh:
            mem['phase'] = 'approach'
        else:
            dts = t - mem['search_start_t']
            hd = 0.18 + 0.15 * (0.5 + 0.5 * math.sin(dts * 1.2))
            sign = mem['search_sign']
            if dts > 6.5:
                mem['search_sign'] = -sign
                mem['search_start_t'] = t
            return {'vx': 0.0, 'wz': 1.3 * sign, 'head_down': hd, 'kick': None}

    if not has_pos:
        mem['phase'] = 'search'
        mem['search_start_t'] = t
        return {'vx': 0.0, 'wz': 1.3 * mem['search_sign'], 'head_down': 0.25, 'kick': None}

    dist = math.hypot(bf, bl)

    if mem['foot'] is None and dist < 0.5:
        mem['foot'] = 'left' if bl >= 0 else 'right'

    # APPROACH: walk toward offset point so we arrive with ball on correct side
    if mem['phase'] == 'approach':
        if dist < 0.26:
            mem['phase'] = 'align'
            mem['align_start_t'] = t
            mem['zone_count'] = 0
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.05, 'kick': None}

        if mem['foot'] == 'left':
            side_off = 0.05
        elif mem['foot'] == 'right':
            side_off = -0.05
        else:
            side_off = 0.0

        tb = math.atan2(bl - side_off, bf) if bf > -0.02 else math.atan2(bl - side_off, bf)
        wz = clamp(2.5 * tb, -1.3, 1.3)

        if abs(tb) > 0.6:
            vx = 0.0
        elif abs(tb) > 0.3:
            vx = 0.12
        else:
            vx = 0.28

        if dist < 0.5:
            vx = min(vx, 0.18)
        if dist < 0.35:
            vx = min(vx, 0.1)

        if dist > 0.6:
            hd = 0.2
        elif dist > 0.35:
            hd = 0.3
        else:
            hd = 0.15
        return {'vx': vx, 'wz': wz, 'head_down': hd, 'kick': None}

    # ALIGN: bang-bang into kick zone, then stop, then kick
    if mem['phase'] == 'align':
        if mem['foot'] is None:
            mem['foot'] = 'left' if bl >= 0 else 'right'
        if mem['align_start_t'] is None:
            mem['align_start_t'] = t

        if mem['foot'] == 'left':
            tgt_bl = 0.080
            bl_lo, bl_hi = 0.062, 0.102
        else:
            tgt_bl = -0.080
            bl_lo, bl_hi = -0.102, -0.062
        tgt_bf = 0.080
        bf_lo, bf_hi = 0.065, 0.095

        in_zone = (bf_lo <= bf <= bf_hi) and (bl_lo <= bl <= bl_hi)

        if in_zone:
            mem['zone_count'] += 1
            if mem['zone_count'] >= 3:
                bwx, bwy = ball_world(bf, bl)
                mem['prekick_bw'] = (bwx, bwy)
                return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': mem['foot']}
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
        else:
            mem['zone_count'] = 0

        if t - mem['align_start_t'] > 12.0:
            mem['phase'] = 'approach'
            mem['align_start_t'] = None
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.1, 'kick': None}

        if dist > 0.4:
            mem['abort_count'] += 1
            if mem['abort_count'] > 2:
                mem['phase'] = 'approach'
                mem['abort_count'] = 0
                return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.15, 'kick': None}
        else:
            mem['abort_count'] = 0

        ef = bf - tgt_bf
        el = bl - tgt_bl

        # Dangerously close: back off before alignment
        if bf < 0.055:
            vx = -0.12
            wz = 0.0
        elif abs(el) > 0.015:
            # Turning left (wz>0) decreases bl; el>0 means bl too large -> turn left
            vx = 0.0
            wz = 0.3 if el > 0 else -0.3
        elif ef > 0.012:
            vx = 0.1
            wz = 0.0
        elif ef < -0.012:
            vx = -0.08
            wz = 0.0
        else:
            vx = 0.0
            wz = 0.0

        return {'vx': vx, 'wz': wz, 'head_down': 0.0, 'kick': None}

    return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
