import math


def _c(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _w(a):
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


def _sgn(v):
    return 1.0 if v >= 0.0 else -1.0


def act(obs, mem):
    t = obs.get('time_s') or 0.0
    yaw = obs.get('yaw_rad')
    if yaw is None:
        yaw = 0.0

    # ---------------- init ----------------
    if 'init' not in mem:
        mem['init'] = True
        mem['state'] = 'search'
        mem['t_state'] = t
        mem['t_prev'] = t
        mem['yaw_prev'] = yaw
        mem['rate_f'] = 0.0          # filtered measured yaw rate
        mem['tg'] = 0.40             # gain: measured_rate / commanded_wz
        mem['wz_last'] = 0.0
        mem['wz_prev'] = 0.0
        mem['wz_steady'] = 0
        mem['vx_last'] = 0.0
        mem['head_cmd'] = 0.35
        mem['spin'] = 1.0
        mem['foot'] = None
        mem['acc'] = 0.0
        mem['sweep'] = 0.0
        mem['search_t0'] = t
        mem['seen'] = False
        mem['kicks'] = 0
        mem['lineups'] = 0

    # ---------------- odometry / turn-rate identification ----------------
    dt = t - mem['t_prev']
    if dt <= 1e-3 or dt > 1.5:
        dt = 0.2
    dyaw = _w(yaw - mem['yaw_prev'])
    mem['t_prev'] = t
    mem['yaw_prev'] = yaw
    mem['sweep'] += abs(dyaw)
    rate = dyaw / dt
    mem['rate_f'] = 0.6 * mem['rate_f'] + 0.4 * rate

    lw = mem['wz_last']
    if abs(lw - mem['wz_prev']) < 0.18 and abs(lw) > 0.3:
        mem['wz_steady'] = mem.get('wz_steady', 0) + 1
    else:
        mem['wz_steady'] = 0
    if mem['wz_steady'] >= 2 and abs(lw) > 0.3:
        inst = _c(abs(mem['rate_f']) / abs(lw), 0.02, 3.0)
        mem['tg'] = _c(0.85 * mem['tg'] + 0.15 * inst, 0.05, 3.0)
    mem['wz_prev'] = lw

    tg = max(mem['tg'], 0.06)

    def wz_for(target_rate, pulse=False):
        """Command needed to actually achieve target_rate (gait has a deadband)."""
        if abs(target_rate) < 0.015:
            return 0.0
        cmd = target_rate / tg
        if abs(cmd) > 1.5:
            cmd = 1.5 * _sgn(cmd)
        if abs(cmd) < 0.45:
            if pulse:
                duty = abs(cmd) / 0.45
                mem['acc'] += duty
                if mem['acc'] >= 1.0:
                    mem['acc'] -= 1.0
                    cmd = 0.45 * _sgn(cmd)
                else:
                    cmd = 0.0
            else:
                cmd = 0.45 * _sgn(cmd)
        return cmd

    def setstate(s):
        if mem['state'] != s:
            mem['state'] = s
            mem['t_state'] = t

    def out(vx, wz, hd, kick=None):
        vx = _c(vx, -0.28, 0.28)
        wz = _c(wz, -1.5, 1.5)
        if abs(vx) < 0.045:
            vx = 0.0
        elif abs(vx) < 0.095:
            vx = 0.095 * _sgn(vx)
        pv = mem['vx_last']
        if vx > pv + 0.10:
            vx = pv + 0.10
        elif vx < pv - 0.14:
            vx = pv - 0.14
        # head rate limit (avoid smearing the camera)
        hd = _c(hd, 0.0, 0.6)
        ph = mem['head_cmd']
        if hd > ph + 0.20:
            hd = ph + 0.20
        elif hd < ph - 0.25:
            hd = ph - 0.25
        mem['head_cmd'] = hd
        mem['vx_last'] = vx
        mem['wz_last'] = wz
        return {'vx': float(vx), 'wz': float(wz),
                'head_down': float(hd), 'kick': kick}

    # ---------------- kick in progress ----------------
    if obs.get('kicking'):
        mem['vx_last'] = 0.0
        mem['wz_last'] = 0.0
        mem['head_cmd'] = 0.0
        setstate('postkick')
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    # ---------------- ball estimate ----------------
    bf = obs.get('ball_forward_m')
    bl = obs.get('ball_left_m')
    age = obs.get('ball_age_s')
    if age is None:
        age = 99.0
    have = (bf is not None) and (bl is not None)
    if have:
        mem['seen'] = True
    spd = obs.get('ball_speed_mps')
    moving = (spd is not None and spd > 0.06)
    vis = bool(obs.get('ball_visible'))

    st = mem['state']
    el = t - mem['t_state']
    late = (t > 48.0)

    # ---------------- post-kick ----------------
    if st == 'postkick':
        if el < 1.2:
            return out(0.0, 0.0, 0.40)
        mem['kicks'] += 1
        mem['foot'] = None
        mem['lineups'] = 0
        setstate('backoff')
        st = 'backoff'
        el = 0.0

    # ---------------- back off, then look again ----------------
    if st == 'backoff':
        if el < 1.6:
            return out(-0.16, 0.0, 0.45)
        mem['foot'] = None
        mem['search_t0'] = t
        mem['sweep'] = 0.0
        setstate('search')
        st = 'search'
        el = 0.0

    # ---------------- relocate (walk to a new vantage point) ----------------
    if st == 'relocate':
        if have and vis and age < 1.0:
            setstate('approach')
            st = 'approach'
            el = 0.0
        elif el < 3.0:
            return out(0.20, 0.0, 0.38)
        else:
            mem['spin'] = -mem['spin']
            mem['search_t0'] = t
            mem['sweep'] = 0.0
            setstate('search')
            st = 'search'
            el = 0.0

    # ---------------- search: arc-turn with steady head tilts ----------------
    if st == 'search':
        if have and (vis or age < 1.0):
            mem['foot'] = None
            setstate('approach')
            st = 'approach'
            el = 0.0
        else:
            if have and age < 20.0 and abs(bl) > 0.03:
                mem['spin'] = 1.0 if bl > 0.0 else -1.0
            tilts = (0.38, 0.22, 0.52)
            hd = tilts[int(mem['sweep'] / 5.4) % 3]
            target = 0.85 * mem['spin']
            wz = wz_for(target)
            # if turning barely works, walk an arc to force rotation
            vx = 0.09
            if (t - mem['search_t0']) > 2.0 and abs(mem['rate_f']) < 0.30:
                vx = 0.16
            if mem['sweep'] > 15.0 or (t - mem['search_t0']) > 17.0:
                mem['sweep'] = 0.0
                setstate('relocate')
                return out(0.18, 0.0, 0.38)
            return out(vx, wz, hd)

    # ---------------- approach ----------------
    if st == 'approach':
        if (not have) or age > 7.0:
            mem['search_t0'] = t
            mem['sweep'] = 0.0
            setstate('search')
            return out(0.09, wz_for(0.85 * mem['spin']), 0.38)
        d = math.hypot(bf, bl)
        b = math.atan2(bl, bf)
        hd = _c(math.atan2(0.17, max(d, 0.12)), 0.18, 0.55)
        if moving and d > 0.25:
            return out(0.0, 0.0, hd)
        if d < 0.24:
            mem['foot'] = 'left' if bl >= -0.005 else 'right'
            mem['lineups'] += 1
            setstate('lineup')
            st = 'lineup'
            el = 0.0
        else:
            if abs(b) > 0.40:
                return out(0.0, wz_for(_c(1.5 * b, -1.1, 1.1)), hd)
            if abs(b) > 0.20:
                return out(0.11, wz_for(_c(1.3 * b, -0.8, 0.8)), hd)
            v = 0.24 if d > 0.48 else 0.15
            return out(v, wz_for(_c(1.1 * b, -0.6, 0.6)), hd)

    # ---------------- lineup: put the ball beside the chosen foot ----------------
    if st == 'lineup':
        if not have:
            mem['search_t0'] = t
            mem['sweep'] = 0.0
            setstate('search')
            return out(0.09, wz_for(0.85 * mem['spin']), 0.38)
        if mem['foot'] is None:
            mem['foot'] = 'left' if bl >= -0.005 else 'right'
        left = (mem['foot'] == 'left')
        s = 1.0 if left else -1.0
        yoff = 0.042 * s

        if moving:
            # ball got bumped: wait for it to stop, then re-approach
            if el > 1.0:
                mem['foot'] = None
                setstate('approach')
            return out(0.0, 0.0, 0.45)

        d = math.hypot(bf, bl)
        if d > 0.40 or bf < 0.025:
            mem['foot'] = None
            if bf < 0.025:
                setstate('backoff')
                return out(-0.15, 0.0, 0.45)
            setstate('approach')
            return out(0.11, 0.0, 0.45)

        # acceptance window for the kick
        if late or mem['lineups'] >= 3:
            fmin, fmax, lmin, lmax = 0.050, 0.115, 0.012, 0.075
        else:
            fmin, fmax, lmin, lmax = 0.058, 0.104, 0.020, 0.066
        ok_f = (fmin <= bf <= fmax)
        blm = bl * s
        ok_l = (lmin <= blm <= lmax)
        if ok_f and ok_l:
            setstate('settle')
            st = 'settle'
            el = 0.0
        else:
            if el > 13.0:
                mem['lineups'] += 1
                mem['foot'] = None
                setstate('backoff')
                return out(-0.15, 0.0, 0.45)
            if t > 52.0 and bf < 0.17:
                setstate('settle')
                st = 'settle'
                el = 0.0
            else:
                hd = 0.55 if bf < 0.30 else 0.45
                aerr = math.atan2(bl, max(bf, 0.08)) - \
                    math.atan2(yoff, max(bf, 0.08))
                ex = bf - 0.082
                tr = _c(1.5 * aerr, -0.9, 0.9)
                if abs(aerr) > 0.22:
                    return out(0.0, wz_for(tr), hd)
                wz = wz_for(tr, pulse=True)
                if ex > 0.075:
                    vx = 0.14
                elif ex > 0.012:
                    vx = 0.10
                elif ex < -0.022:
                    vx = -0.10
                else:
                    vx = 0.0
                return out(vx, wz, hd)

    # ---------------- settle: level head, stand still, kick ----------------
    if st == 'settle':
        foot = mem.get('foot') or ('left' if (have and bl is not None and
                                              bl >= 0.0) else 'right')
        if moving and el > 0.8 and not late:
            mem['foot'] = None
            setstate('approach')
            return out(0.0, 0.0, 0.45)
        hdn = obs.get('head_down')
        if hdn is None:
            hdn = 0.0
        ready = (hdn <= 0.08 and mem['head_cmd'] <= 0.05)
        if el >= 1.0 and (ready or el > 3.0) and abs(mem['vx_last']) < 0.01:
            mem['vx_last'] = 0.0
            mem['wz_last'] = 0.0
            mem['head_cmd'] = 0.0
            mem['foot'] = None
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': foot}
        if el > 6.0:
            mem['lineups'] += 1
            setstate('lineup')
            return out(0.0, 0.0, 0.5)
        return out(0.0, 0.0, 0.0)

    # ---------------- fallback ----------------
    mem['search_t0'] = t
    mem['sweep'] = 0.0
    setstate('search')
    return out(0.09, wz_for(0.85 * mem['spin']), 0.38)
