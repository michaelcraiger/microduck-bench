import math

def _sign(x):
    return 1.0 if x >= 0 else -1.0

def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)

def act(obs, mem):
    t = obs.get('time_s', 0.0)
    bf = obs.get('ball_forward_m')
    bl = obs.get('ball_left_m')
    vis = obs.get('ball_visible', False)
    age = obs.get('ball_age_s')
    kicking = obs.get('kicking', False)

    mem.setdefault('phase', 'search')
    mem.setdefault('search_t0', t)
    STOP = {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    # ---- during a kick: commands ignored; just record that it started ----
    if kicking:
        mem['saw_kick'] = True
        return STOP

    ph = mem['phase']

    # ================= SEARCH =================
    if ph == 'search':
        if vis and bf is not None:
            mem['phase'] = 'approach'
            mem.pop('foot', None)
            mem['last_bf'] = bf
            mem['prog_t'] = t
            ph = 'approach'
        else:
            sweep = (0.18, 0.32, 0.48)[int((t - mem['search_t0']) / 1.5) % 3]
            # forward keeps the learned gait engaged so it actually turns
            return {'vx': 0.14, 'wz': 1.2, 'head_down': sweep, 'kick': None}

    # need a ball estimate (vision or odometry-carried) beyond here
    if bf is None:
        mem['phase'] = 'search'
        mem['search_t0'] = t
        return {'vx': 0.14, 'wz': 1.2, 'head_down': 0.30, 'kick': None}

    # give up the estimate only if far AND stale (never bail when close / beak-blocked)
    if (not vis) and age is not None and age > 4.0 and bf > 0.45:
        mem['phase'] = 'search'
        mem['search_t0'] = t
        return {'vx': 0.14, 'wz': 1.2, 'head_down': 0.30, 'kick': None}

    # lock the kicking foot once reasonably close
    if 'foot' not in mem and bf < 0.60:
        mem['foot'] = 'left' if bl >= -0.02 else 'right'
    foot = mem.get('foot', 'left')
    # aim the ball OUT at the kicking foot, not centered
    bl_tgt = 0.07 if foot == 'left' else -0.07

    def head_for(x):
        if x > 0.50:
            return 0.20
        if x > 0.32:
            return 0.34
        return 0.46

    def lat_ok():
        if foot == 'left':
            return 0.0 <= bl <= 0.13
        return -0.13 <= bl <= 0.0

    # ================= APPROACH =================
    if ph == 'approach':
        # close enough and lined up -> stop and commit to the kick
        if bf <= 0.24 and lat_ok():
            mem['phase'] = 'settle'
            mem['settle_t0'] = t
            return STOP

        # arrived but lateral is wrong -> back off and re-line-up
        if bf < 0.17 and not lat_ok():
            mem['phase'] = 'backup'
            mem['backup_t0'] = t
            return {'vx': -0.18, 'wz': 0.0, 'head_down': 0.40, 'kick': None}

        # heading toward an offset point so the ball ends at the kicking foot
        herr = math.atan2(bl - bl_tgt, max(bf, 0.12))
        wz = _clamp(1.8 * herr, -1.2, 1.2)
        if abs(herr) <= 0.06:
            wz = 0.0
        elif abs(wz) < 0.28:
            wz = 0.28 * _sign(wz)

        if abs(herr) > 0.6:
            vx = 0.16            # mostly turning, but keep the gait engaged
        elif bf > 0.55:
            vx = 0.28
        elif bf > 0.38:
            vx = 0.24
        elif bf > 0.28:
            vx = 0.20
        else:
            vx = 0.18            # final close-in: must stay above the dead-zone

        # stall detection: if we're not getting closer, drive harder
        if bf < mem.get('last_bf', bf) - 0.015:
            mem['last_bf'] = bf
            mem['prog_t'] = t
        elif t - mem.get('prog_t', t) > 3.0 and bf > 0.24:
            vx = max(vx, 0.26)

        return {'vx': vx, 'wz': _clamp(wz, -1.5, 1.5),
                'head_down': head_for(bf), 'kick': None}

    # ================= BACKUP: regain range to re-aim =================
    if ph == 'backup':
        if bf > 0.36 or (t - mem.get('backup_t0', t)) > 4.0:
            mem['phase'] = 'approach'
            mem['last_bf'] = bf
            mem['prog_t'] = t
            return STOP
        herr = math.atan2(bl - bl_tgt, max(bf, 0.20))
        wz = _clamp(1.6 * herr, -0.8, 0.8)
        if abs(herr) > 0.06 and abs(wz) < 0.28:
            wz = 0.28 * _sign(wz)
        return {'vx': -0.18, 'wz': wz, 'head_down': 0.40, 'kick': None}

    # ================= SETTLE -> KICK (commit; do not bounce) =================
    if ph == 'settle':
        # stopped + level head for the required dwell, then kick
        if t - mem['settle_t0'] >= 1.2:
            mem['phase'] = 'kickwait'
            mem['kick_t'] = t
            mem['saw_kick'] = False
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': foot}
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    # ================= WAIT FOR KICK TO FINISH, THEN RETRY =================
    if ph == 'kickwait':
        # kick finished (we saw it run) or it never registered after a while -> retry
        if mem.get('saw_kick', False) or (t - mem.get('kick_t', t) > 1.4):
            mem['phase'] = 'search'
            mem['search_t0'] = t
            for k in ('foot', 'settle_t0', 'saw_kick', 'last_bf', 'prog_t'):
                mem.pop(k, None)
            return {'vx': 0.14, 'wz': 1.2, 'head_down': 0.30, 'kick': None}
        return STOP

    return STOP
