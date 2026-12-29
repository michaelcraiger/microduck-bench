import math

def _sign(x):
    return 1.0 if x >= 0 else -1.0

def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)

def _wzf(v, thr=0.06, fl=0.32):
    if abs(v) < thr:
        return 0.0
    if abs(v) < fl:
        return fl * _sign(v)
    return _clamp(v, -1.5, 1.5)

def _vxf(v, thr=0.03, fl=0.09):
    if abs(v) < thr:
        return 0.0
    if abs(v) < fl:
        return fl * _sign(v)
    return _clamp(v, -0.3, 0.3)

def act(obs, mem):
    t = obs.get('time_s', 0.0)
    bf = obs.get('ball_forward_m')
    bl = obs.get('ball_left_m')
    vis = obs.get('ball_visible', False)
    age = obs.get('ball_age_s')
    spd = obs.get('ball_speed_mps')
    kicking = obs.get('kicking', False)

    mem.setdefault('phase', 'search')
    mem.setdefault('search_t0', t)
    mem.setdefault('kicks', 0)
    STOP = {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    # ---- during a kick: commands ignored ----
    if kicking:
        mem['was_kicking'] = True
        return STOP

    # ---- kick just finished: sim ends on success; if we're still here, retry ----
    if mem.get('was_kicking', False):
        mem['was_kicking'] = False
        mem['kicks'] = mem.get('kicks', 0) + 1
        mem['phase'] = 'search'
        mem['search_t0'] = t
        mem.pop('foot', None)
        mem.pop('near_t0', None)
        mem.pop('settle_t0', None)
        return {'vx': 0.0, 'wz': 1.3, 'head_down': 0.3, 'kick': None}

    ph = mem['phase']

    # ================= SEARCH =================
    if ph == 'search':
        if vis and bf is not None:
            mem['phase'] = 'far'
            mem.pop('foot', None)
        else:
            sweep = (0.20, 0.35, 0.50)[int((t - mem['search_t0']) / 1.5) % 3]
            # forward keeps the learned gait engaged so it actually turns
            return {'vx': 0.13, 'wz': 1.3, 'head_down': sweep, 'kick': None}

    # need a ball estimate (vision or odometry-carried) beyond here
    if bf is None:
        mem['phase'] = 'search'
        mem['search_t0'] = t
        return {'vx': 0.13, 'wz': 1.3, 'head_down': 0.30, 'kick': None}

    d = math.hypot(bf, bl)

    # give up the estimate only if far AND stale (never bail when close / blocked by beak)
    if (not vis) and age is not None and age > 3.0 and d > 0.40:
        mem['phase'] = 'search'
        mem['search_t0'] = t
        return {'vx': 0.13, 'wz': 1.3, 'head_down': 0.30, 'kick': None}

    # choose the kicking foot once reasonably close, then lock it
    if 'foot' not in mem and bf < 0.55:
        mem['foot'] = 'left' if bl >= -0.03 else 'right'
    foot = mem.get('foot', 'left')
    # put the ball OUT at the kicking foot, not centered
    bl_tgt = 0.085 if foot == 'left' else -0.085

    def lat_ok(wide=False):
        lo = 0.03 if wide else 0.045
        hi = 0.16 if wide else 0.14
        if foot == 'left':
            return lo <= bl <= hi
        return -hi <= bl <= -lo

    def head_for(dist):
        if dist > 0.45:
            return 0.22
        if dist > 0.28:
            return 0.38
        return 0.48

    # kick-ready (trunk frame): forward plateau ~0.12-0.23, ball offset to foot
    ready_now = (0.12 <= bf <= 0.23) and lat_ok(wide=True)

    # ================= FAR: set the lateral line (turning works out here) =================
    if ph == 'far':
        if bf <= 0.32:
            mem['phase'] = 'near'
            mem['near_t0'] = t
        else:
            herr = math.atan2(bl - bl_tgt, max(bf, 0.15))
            wz = _wzf(2.0 * herr, 0.05, 0.40)
            if abs(herr) > 0.5:
                vx = 0.12
            elif bf > 0.55:
                vx = 0.28
            elif bf > 0.40:
                vx = 0.20
            else:
                vx = 0.15
            return {'vx': vx, 'wz': _clamp(wz, -1.2, 1.2),
                    'head_down': head_for(bf), 'kick': None}

    # ================= BACKUP: regain range to re-aim lateral =================
    if ph == 'backup':
        if bf > 0.40:
            mem['phase'] = 'far'
            return STOP
        herr = math.atan2(bl - bl_tgt, max(bf, 0.20))
        wz = _wzf(1.8 * herr, 0.05, 0.40)
        return {'vx': -0.12, 'wz': _clamp(wz, -0.8, 0.8),
                'head_down': 0.40, 'kick': None}

    # ================= NEAR: walk straight in, hold the offset =================
    if ph == 'near':
        mem.setdefault('near_t0', t)

        if ready_now:
            mem['phase'] = 'settle'
            mem['settle_t0'] = t
            return STOP

        # arrived but lateral is wrong -> back off and re-line-up (don't grind in place)
        if bf < 0.10 or (bf < 0.23 and not lat_ok(wide=True)):
            mem['phase'] = 'backup'
            return {'vx': -0.12, 'wz': 0.0, 'head_down': 0.40, 'kick': None}

        # stuck-close timeout: take the shot if the offset is at all usable
        if (t - mem['near_t0']) > 9.0 and lat_ok(wide=True) and bf <= 0.26:
            mem['phase'] = 'settle'
            mem['settle_t0'] = t
            return STOP

        # walk straight in; only tiny lateral trim (turning is weak here)
        herr = math.atan2(bl - bl_tgt, max(bf, 0.12))
        wz = _wzf(1.4 * herr, 0.08, 0.30)
        vx = 0.12 if bf > 0.24 else 0.10
        return {'vx': vx, 'wz': _clamp(wz, -0.5, 0.5),
                'head_down': 0.46, 'kick': None}

    # ================= SETTLE -> KICK =================
    if ph == 'settle':
        # stopped -> bf/bl are frozen; verify still inside the (wide) window
        if not ((0.11 <= bf <= 0.25) and lat_ok(wide=True)):
            mem['phase'] = 'near'
            mem['near_t0'] = t
            return STOP
        if (t - mem['settle_t0']) >= 0.8:
            mem['was_kicking'] = True
            mem['phase'] = 'kickwait'
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': foot}
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    if ph == 'kickwait':
        return STOP

    return STOP
