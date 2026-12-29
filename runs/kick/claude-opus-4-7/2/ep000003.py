import math

def act(obs, mem):
    t = obs['time_s']
    x = obs.get('x_m', 0.0)
    y = obs.get('y_m', 0.0)
    yaw = obs.get('yaw_rad', 0.0)

    def clamp(v, lo, hi):
        return max(lo, min(hi, v))

    if 'init' not in mem:
        mem['init'] = True
        mem['phase'] = 'search'
        mem['foot'] = None
        mem['search_sign'] = 1
        mem['search_start_t'] = t
        mem['ball_world'] = None
        mem['prekick_world'] = None
        mem['post_kick_t'] = None
        mem['kick_fired'] = False
        mem['done'] = False
        mem['zone_count'] = 0
        mem['stop_count'] = 0
        mem['retries'] = 0
        mem['align_start_t'] = None

    if obs.get('kicking'):
        mem['kick_fired'] = True
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    if mem['done']:
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    bf = obs.get('ball_forward_m')
    bl = obs.get('ball_left_m')
    bage = obs.get('ball_age_s')
    has_pos = bf is not None and bl is not None
    fresh = has_pos and (bage is not None and bage < 0.6)

    # Integrate ball world position from any recent sighting
    if has_pos and (bage is None or bage < 2.0):
        c, s = math.cos(yaw), math.sin(yaw)
        mem['ball_world'] = (x + bf * c - bl * s, y + bf * s + bl * c)

    def ball_rel():
        if mem['ball_world'] is None:
            return None, None
        bx, by = mem['ball_world']
        dx, dy = bx - x, by - y
        c, s = math.cos(yaw), math.sin(yaw)
        return dx * c + dy * s, -dx * s + dy * c

    # Post-kick: transition to evaluate
    if mem['kick_fired']:
        mem['kick_fired'] = False
        mem['post_kick_t'] = t
        mem['phase'] = 'evaluate'

    if mem['phase'] == 'evaluate':
        moved = False
        if mem['prekick_world'] is not None and mem['ball_world'] is not None:
            d = math.hypot(mem['ball_world'][0] - mem['prekick_world'][0],
                           mem['ball_world'][1] - mem['prekick_world'][1])
            if d > 0.32:
                moved = True
        bs = obs.get('ball_speed_mps')
        if bs is not None and bs > 0.2:
            moved = True
        if moved:
            mem['done'] = True
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
        if t - mem['post_kick_t'] < 2.5:
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.2, 'kick': None}
        # Retry with the other foot
        mem['phase'] = 'approach'
        mem['foot'] = 'right' if mem['foot'] == 'left' else 'left'
        mem['zone_count'] = 0
        mem['stop_count'] = 0
        mem['align_start_t'] = None
        mem['retries'] += 1

    # SEARCH: spin and sweep head
    if mem['phase'] == 'search':
        if fresh:
            mem['phase'] = 'approach'
            if mem['foot'] is None:
                mem['foot'] = 'left' if bl >= 0 else 'right'
        else:
            dts = t - mem['search_start_t']
            hd = 0.25 + 0.10 * math.sin(dts * 1.3)
            sign = mem['search_sign']
            if dts > 8.0:
                mem['search_sign'] = -sign
                mem['search_start_t'] = t
            return {'vx': 0.0, 'wz': 1.45 * sign, 'head_down': hd, 'kick': None}

    bf_e, bl_e = ball_rel()
    if bf_e is None:
        mem['phase'] = 'search'
        mem['search_start_t'] = t
        return {'vx': 0.0, 'wz': 1.45 * mem['search_sign'], 'head_down': 0.25, 'kick': None}

    dist = math.hypot(bf_e, bl_e)

    if mem['foot'] is None:
        mem['foot'] = 'left' if bl_e >= 0 else 'right'

    side_tgt = 0.080 if mem['foot'] == 'left' else -0.080

    # APPROACH: aim at offset target so we arrive with ball on correct foot side
    if mem['phase'] == 'approach':
        if bf_e < 0.18 and bf_e > 0.03 and abs(bl_e) < 0.16 and abs(bl_e - side_tgt) < 0.14:
            mem['phase'] = 'align'
            mem['align_start_t'] = t
            mem['zone_count'] = 0
            mem['stop_count'] = 0
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.10, 'kick': None}

        # Target point in robot frame (ball shifted by -side_tgt laterally)
        tgt_x = max(0.05, bf_e)
        tgt_y = bl_e - side_tgt if dist < 0.6 else bl_e
        tb = math.atan2(tgt_y, tgt_x)

        if abs(tb) > 0.55:
            wz = 1.3 if tb > 0 else -1.3
            vx = 0.0
        elif abs(tb) > 0.22:
            wz = clamp(3.0 * tb, -1.1, 1.1)
            vx = 0.18
        else:
            wz = clamp(2.5 * tb, -0.7, 0.7)
            if dist > 0.55:
                vx = 0.30
            elif dist > 0.32:
                vx = 0.26
            else:
                vx = 0.22

        hd = 0.30 if dist > 0.55 else (0.22 if dist > 0.32 else 0.12)
        return {'vx': vx, 'wz': wz, 'head_down': hd, 'kick': None}

    # ALIGN: bang-bang into kick zone, then stop and kick
    if mem['phase'] == 'align':
        bf_lo, bf_hi = 0.065, 0.098
        if mem['foot'] == 'left':
            bl_lo, bl_hi = 0.062, 0.108
        else:
            bl_lo, bl_hi = -0.108, -0.062

        in_zone = (bf_lo <= bf_e <= bf_hi) and (bl_lo <= bl_e <= bl_hi)

        if in_zone:
            mem['zone_count'] += 1
            mem['stop_count'] += 1
            if mem['zone_count'] >= 2 and mem['stop_count'] >= 2:
                mem['prekick_world'] = mem['ball_world']
                return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': mem['foot']}
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

        mem['zone_count'] = 0

        if t - mem['align_start_t'] > 11.0:
            mem['phase'] = 'approach'
            mem['align_start_t'] = None
            mem['foot'] = 'right' if mem['foot'] == 'left' else 'left'
            mem['retries'] += 1
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.15, 'kick': None}

        if dist > 0.35 or bf_e > 0.25:
            mem['phase'] = 'approach'
            mem['align_start_t'] = None
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.20, 'kick': None}

        el = bl_e - side_tgt

        # Too close: back up
        if bf_e < 0.045:
            mem['stop_count'] = 0
            return {'vx': -0.20, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

        # Ball still ahead: walk forward with lateral correction via wz
        if bf_e > 0.10:
            mem['stop_count'] = 0
            wz = clamp(4.5 * el, -0.7, 0.7)
            # ensure wz is nonzero enough to actually turn when we need to
            if 0.01 < abs(wz) < 0.35:
                wz = 0.35 if wz > 0 else -0.35
            return {'vx': 0.20, 'wz': wz, 'head_down': 0.05, 'kick': None}

        # bf in [0.045, 0.10] but not in zone: lateral or forward tweak
        if abs(el) > 0.014:
            mem['stop_count'] = 0
            wz = 0.85 if el > 0 else -0.85
            return {'vx': 0.0, 'wz': wz, 'head_down': 0.05, 'kick': None}

        if bf_e < 0.065:
            mem['stop_count'] = 0
            return {'vx': -0.18, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

        # Tiny forward nudge
        mem['stop_count'] = 0
        return {'vx': 0.18, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
