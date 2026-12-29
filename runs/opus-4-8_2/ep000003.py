import math

def _sign(x):
    return 1.0 if x >= 0 else -1.0

def _clamp(v, lo, hi):
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v

def _wz_floor(v, thr=0.1, floor=0.55):
    # turn dead-zone: either ~0 or at least `floor` magnitude
    if abs(v) < thr:
        return 0.0
    if abs(v) < floor:
        return floor * _sign(v)
    return v

def _vx_floor(v, thr=0.02, floor=0.09):
    if abs(v) < thr:
        return 0.0
    if abs(v) < floor:
        return floor * _sign(v)
    return v

def act(obs, mem):
    t = obs.get('time_s', 0.0)
    bf = obs.get('ball_forward_m')
    bl = obs.get('ball_left_m')
    vis = obs.get('ball_visible', False)
    age = obs.get('ball_age_s')
    spd = obs.get('ball_speed_mps')
    yaw = obs.get('yaw_rad', 0.0)

    mem.setdefault('state', 'search')

    # ---- during a kick, commands ignored ----
    if obs.get('kicking', False):
        mem['was_kicking'] = True
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    # ---- kick just finished -> evaluate ----
    if mem.get('was_kicking', False):
        mem['was_kicking'] = False
        moved = (spd is not None and spd > 0.08) or \
                (bf is not None and bf > 0.22) or (not vis and age is not None)
        if moved:
            mem['state'] = 'done'
        else:
            mem['state'] = 'search'
            mem['search_t0'] = t
            mem['search_yaw0'] = yaw
            mem['search_last_check'] = t
            mem['search_lastyaw'] = yaw
            mem['search_boost'] = 0.0

    st = mem['state']
    stand = {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    if st == 'done':
        return stand

    # ================= SEARCH =================
    if st == 'search':
        if vis and bf is not None:
            mem['state'] = 'approach'
            st = 'approach'
        else:
            mem.setdefault('search_t0', t)
            mem.setdefault('search_last_check', t)
            mem.setdefault('search_lastyaw', yaw)
            mem.setdefault('search_boost', 0.0)

            # Detect whether we are actually rotating; if stuck, add forward
            # to keep the learned gait engaged (tight circle).
            if t - mem['search_last_check'] >= 3.0:
                dyaw = abs(math.atan2(math.sin(yaw - mem['search_lastyaw']),
                                      math.cos(yaw - mem['search_lastyaw'])))
                if dyaw < 0.25:
                    mem['search_boost'] = min(0.22, mem['search_boost'] + 0.06)
                mem['search_last_check'] = t
                mem['search_lastyaw'] = yaw

            # vertical head scan: ball distance varies 0.35..0.90 m
            phase = int((t - mem['search_t0']) / 1.5) % 3
            head = (0.15, 0.35, 0.50)[phase]

            vx = 0.12 + mem['search_boost']
            return {'vx': _clamp(vx, 0.0, 0.3), 'wz': 1.5,
                    'head_down': head, 'kick': None}

    # Need a ball estimate from here on.
    if bf is None:
        mem['state'] = 'search'
        mem['search_t0'] = t
        mem['search_last_check'] = t
        mem['search_lastyaw'] = yaw
        mem['search_boost'] = 0.0
        return {'vx': 0.12, 'wz': 1.5, 'head_down': 0.30, 'kick': None}

    d = math.hypot(bf, bl)

    def head_for(dist):
        if dist > 0.45:
            return 0.25
        if dist > 0.25:
            return 0.40
        return 0.50

    # ================= APPROACH =================
    if st == 'approach':
        # lost for too long and still far -> search again
        if (age is not None and age > 7.0 and not vis and d > 0.30):
            mem['state'] = 'search'
            mem['search_t0'] = t
            mem['search_last_check'] = t
            mem['search_lastyaw'] = yaw
            mem['search_boost'] = 0.0
            return {'vx': 0.12, 'wz': 1.5, 'head_down': 0.30, 'kick': None}

        if d < 0.20:
            mem['foot'] = 'left' if bl >= 0 else 'right'
            mem['state'] = 'align'
            mem['align_t0'] = t
            return {'vx': 0.0, 'wz': 0.0, 'head_down': head_for(d), 'kick': None}

        herr = math.atan2(bl, bf)
        if abs(herr) > 0.30:
            # mostly turn, keep a little forward so the gait engages the turn
            wz = _wz_floor(_clamp(2.5 * herr, -1.5, 1.5), 0.1, 0.6)
            vx = 0.10
        else:
            wz = _wz_floor(_clamp(2.0 * herr, -1.2, 1.2), 0.08, 0.5)
            if d > 0.45:
                vx = 0.28
            elif d > 0.28:
                vx = 0.20
            else:
                vx = 0.14
        return {'vx': vx, 'wz': wz, 'head_down': head_for(d), 'kick': None}

    # foot & target windows (trunk frame)
    foot = mem.get('foot', 'left')
    # desired ball lateral position in trunk frame (foot offset + contact offset)
    tgt_side = 0.05 if foot == 'left' else -0.05
    tgt_fwd = 0.08

    def in_window(strict):
        if foot == 'left':
            s_ok = (0.02 <= bl <= 0.085) if strict else (0.01 <= bl <= 0.11)
        else:
            s_ok = (-0.085 <= bl <= -0.02) if strict else (-0.11 <= bl <= -0.01)
        f_ok = (0.055 <= bf <= 0.105) if strict else (0.045 <= bf <= 0.125)
        return s_ok and f_ok

    # ================= ALIGN =================
    if st == 'align':
        # drifted far -> re-approach
        if d > 0.26:
            mem['state'] = 'approach'
            return {'vx': 0.0, 'wz': 0.0, 'head_down': head_for(d), 'kick': None}

        align_elapsed = t - mem.get('align_t0', t)

        # good window -> settle & kick
        if in_window(True) or (align_elapsed > 6.0 and in_window(False)):
            mem['state'] = 'settle'
            mem['settle_t0'] = t
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

        # lateral servo via turning (positive wz reduces ball_left)
        es = bl - tgt_side
        wz = _wz_floor(_clamp(3.5 * es, -0.9, 0.9), 0.012, 0.5)

        # forward creep toward target forward distance
        fe = bf - tgt_fwd
        if fe > 0.02:
            vx = _vx_floor(_clamp(1.5 * fe, 0.0, 0.14), 0.0, 0.10)
        elif fe < -0.02:
            vx = -0.10
        else:
            vx = 0.0

        return {'vx': vx, 'wz': wz, 'head_down': 0.45, 'kick': None}

    # ================= SETTLE -> KICK =================
    if st == 'settle':
        # if drifted out of (relaxed) window, realign
        if not in_window(False):
            mem['state'] = 'align'
            mem['align_t0'] = t
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.45, 'kick': None}

        if t - mem.get('settle_t0', t) >= 1.0:
            mem['was_kicking'] = True
            mem['state'] = 'kick_wait'
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': foot}
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    if st == 'kick_wait':
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    return stand
