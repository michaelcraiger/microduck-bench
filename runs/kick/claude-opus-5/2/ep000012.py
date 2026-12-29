import math

_P = {
    'F': (0.25, 0.0),
    'f': (0.14, 0.0),
    'l': (0.12, 1.45),
    'r': (0.12, -1.45),
    'b': (-0.22, 0.0),
    's': (0.0, 0.0),
}

# (forward, |lateral|) stand-still targets for the kick, cycled on failure.
_TGT = ((0.084, 0.042), (0.095, 0.052), (0.072, 0.033),
        (0.090, 0.062), (0.080, 0.025), (0.104, 0.046))

_TWOPI = 6.283185307179586


def _c(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _wrap(a):
    return (a + math.pi) % _TWOPI - math.pi


def act(obs, mem):
    t = obs.get('time_s')
    t = 0.0 if t is None else float(t)
    x = obs.get('x_m')
    x = 0.0 if x is None else float(x)
    y = obs.get('y_m')
    y = 0.0 if y is None else float(y)
    yaw = obs.get('yaw_rad')
    yaw = 0.0 if yaw is None else float(yaw)
    kicking = bool(obs.get('kicking'))

    # ------------------------------------------------------------------ init
    if 'init' not in mem:
        mem['init'] = True
        mem['st'] = 'search'
        mem['t_st'] = t
        mem['tp'] = t
        mem['xp'] = x
        mem['yp'] = y
        mem['yawp'] = yaw
        mem['om'] = 0.60        # measured arc yaw rate   [rad/s]
        mem['R'] = 0.16         # measured forward per radian during arc
        mem['vs'] = 0.095       # measured speed at 'f'
        mem['vF'] = 0.105       # measured speed at 'F'
        mem['vb'] = 0.030       # measured speed at 'b'
        mem['lp'] = 's'
        mem['stall'] = 0
        mem['unstick'] = -9.0
        mem['bx'] = None
        mem['by'] = None
        mem['tball'] = -99.0
        mem['rej'] = 0
        mem['side'] = 0.0
        mem['ti'] = 0
        mem['kicks'] = 0
        mem['t_kick'] = -99.0
        mem['pre'] = None
        mem['spin'] = 1.0
        mem['rot'] = 0.0
        mem['goal'] = None
        mem['nset'] = 0
        mem['walk'] = -9.0

    # -------------------------------------------------------------- odometry
    dt = t - mem['tp']
    if dt <= 1e-3 or dt > 1.0:
        dt = 0.2
    dtn = _c(dt, 0.12, 0.35)
    dx = x - mem['xp']
    dy = y - mem['yp']
    dyaw = _wrap(yaw - mem['yawp'])
    fwd = dx * math.cos(mem['yawp']) + dy * math.sin(mem['yawp'])
    disp = math.hypot(dx, dy)
    mem['tp'] = t
    mem['xp'] = x
    mem['yp'] = y
    mem['yawp'] = yaw
    mem['rot'] += abs(dyaw)

    # ------------------------------------------------------- kick in progress
    if kicking:
        mem['lp'] = 's'
        mem['stall'] = 0
        mem['st'] = 'post'
        mem['t_st'] = t
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    # ------------------------------------------- online gait identification
    lp = mem['lp']
    if (t - mem['t_kick']) > 3.8:
        if lp == 'l' or lp == 'r':
            w = abs(dyaw) / dt
            if w > 0.06:
                mem['om'] = _c(0.85 * mem['om'] + 0.15 * w, 0.15, 1.40)
                rr = fwd / max(abs(dyaw), 1e-3)
                mem['R'] = _c(0.85 * mem['R'] + 0.15 * _c(rr, 0.0, 0.5),
                              0.03, 0.45)
        elif lp == 'f':
            if fwd > 0.0:
                mem['vs'] = _c(0.8 * mem['vs'] + 0.2 * (fwd / dt), 0.04, 0.30)
        elif lp == 'F':
            if fwd > 0.0:
                mem['vF'] = _c(0.8 * mem['vF'] + 0.2 * (fwd / dt), 0.04, 0.35)
        elif lp == 'b':
            mem['vb'] = _c(0.8 * mem['vb'] + 0.2 * max(-fwd / dt, 0.0),
                           0.004, 0.25)

    # the gait sometimes locks up completely: detect and break out
    if lp in ('F', 'f', 'l', 'r', 'b'):
        if disp < 0.004 and abs(dyaw) < 0.015:
            mem['stall'] += 1
        else:
            mem['stall'] = 0
    else:
        mem['stall'] = 0
    if mem['stall'] >= 8:
        mem['stall'] = 0
        mem['unstick'] = t + 1.2

    # ------------------------------------------------------- sighting fusion
    bfo = obs.get('ball_forward_m')
    blo = obs.get('ball_left_m')
    age_o = obs.get('ball_age_s')
    spd = obs.get('ball_speed_mps')
    spd = 0.0 if spd is None else float(spd)

    if (bfo is not None) and (blo is not None) and (age_o is not None) \
            and float(age_o) < 0.25:
        bfo = float(bfo)
        blo = float(blo)
        do = math.hypot(bfo, blo)
        if 0.03 <= do <= 1.70:
            cy = math.cos(yaw)
            sy = math.sin(yaw)
            wx = x + cy * bfo - sy * blo
            wy = y + sy * bfo + cy * blo
            ok = True
            if (mem['bx'] is not None and (t - mem['tball']) < 2.5
                    and spd < 0.12 and mem['rej'] < 3
                    and (t - mem['t_kick']) > 4.0):
                if math.hypot(wx - mem['bx'], wy - mem['by']) > 0.33:
                    ok = False
                    mem['rej'] += 1
            if ok:
                if mem['pre'] is not None:
                    if math.hypot(wx - mem['pre'][0],
                                  wy - mem['pre'][1]) < 0.17:
                        mem['ti'] += 1          # last aim did not connect
                    mem['pre'] = None
                mem['rej'] = 0
                if mem['bx'] is None or (t - mem['tball']) > 0.6:
                    mem['bx'] = wx
                    mem['by'] = wy
                else:
                    mem['bx'] = 0.6 * mem['bx'] + 0.4 * wx
                    mem['by'] = 0.6 * mem['by'] + 0.4 * wy
                mem['tball'] = t

    have = mem['bx'] is not None
    if have:
        cy = math.cos(yaw)
        sy = math.sin(yaw)
        rx = mem['bx'] - x
        ry = mem['by'] - y
        bf = cy * rx + sy * ry
        bl = -sy * rx + cy * ry
        bd = math.hypot(bf, bl)
        bage = t - mem['tball']
    else:
        bf = 0.0
        bl = 0.0
        bd = 9.0
        bage = 99.0
    rolling = (spd > 0.15 and age_o is not None and float(age_o) < 0.8)

    # ---------------------------------------------------------------- helpers
    def emit(p, hd, kick=None):
        vx, wz = _P[p]
        if kick is not None:
            vx = 0.0
            wz = 0.0
            mem['lp'] = 's'
        else:
            mem['lp'] = p
        return {'vx': float(vx), 'wz': float(wz),
                'head_down': float(_c(hd, 0.0, 0.6)), 'kick': kick}

    def go(s):
        if mem['st'] != s:
            mem['st'] = s
            mem['t_st'] = t

    def to_search():
        if mem['st'] != 'search':
            mem['rot'] = 0.0
            mem['goal'] = None
            mem['side'] = 0.0
            if have and bage < 30.0 and abs(bl) > 0.04:
                mem['spin'] = 1.0 if bl > 0.0 else -1.0
            go('search')

    def pred(p, b_f, b_l):
        """one-tick prediction of the ball in the trunk frame"""
        if p == 'f':
            return b_f - mem['vs'] * dtn, b_l
        if p == 'F':
            return b_f - mem['vF'] * dtn, b_l
        if p == 'b':
            return b_f + mem['vb'] * dtn, b_l
        if p == 's':
            return b_f, b_l
        sg = 1.0 if p == 'l' else -1.0
        dth = sg * mem['om'] * dtn
        ax = mem['R'] * math.sin(abs(dth))
        ay = sg * mem['R'] * (1.0 - math.cos(dth))
        px = b_f - ax
        py = b_l - ay
        cc = math.cos(dth)
        ss = math.sin(dth)
        return px * cc + py * ss, -px * ss + py * cc

    # which foot / where the ball must sit at the moment of the kick
    if mem['side'] == 0.0 and have and bd < 0.75 and bage < 2.0:
        mem['side'] = 1.0 if bl >= -0.005 else -1.0
    sd = mem['side']
    if sd == 0.0:
        sd = 1.0 if (have and bl >= 0.0) else -1.0
    tf, tlm = _TGT[mem['ti'] % len(_TGT)]
    tl = tlm * sd

    st = mem['st']
    el = t - mem['t_st']

    # -------------------------------------------------------------- overrides
    if t < mem['unstick']:
        if st in ('fine', 'settle'):
            return emit('l', 0.40)
        return emit('F', 0.40)

    if el > 16.0 and st != 'search':
        to_search()
        st = mem['st']
        el = 0.0

    # late in the run, take the shot we have rather than none at all
    if (t > 50.0 and mem['kicks'] == 0 and have and bage < 8.0
            and 0.03 < bf < 0.30 and abs(bl) < 0.14
            and st not in ('settle', 'post')):
        go('settle')
        st = 'settle'
        el = 0.0

    # ------------------------------------------------------------------ post
    if st == 'post':
        if el < 0.7:
            return emit('s', 0.30)
        mem['side'] = 0.0
        mem['nset'] = 0
        mem['rej'] = 0
        if have and bd < 0.34:
            mem['goal'] = None
            go('retreat')
        else:
            to_search()
        st = mem['st']
        el = 0.0

    # --------------------------------------------------------------- retreat
    if st == 'retreat':
        if mem['goal'] is None:
            if have:
                ux = x - mem['bx']
                uy = y - mem['by']
                n = math.hypot(ux, uy)
                if n < 0.03:
                    ux = -math.cos(yaw)
                    uy = -math.sin(yaw)
                    n = 1.0
                mem['goal'] = (mem['bx'] + 0.42 * ux / n,
                               mem['by'] + 0.42 * uy / n)
            else:
                mem['goal'] = (x - 0.35 * math.cos(yaw),
                               y - 0.35 * math.sin(yaw))
        gx, gy = mem['goal']
        grx = gx - x
        gry = gy - y
        gd = math.hypot(grx, gry)
        gb = _wrap(math.atan2(gry, grx) - yaw)
        done = (gd < 0.10) or (gd < 0.24 and abs(gb) > 1.0) or (el > 11.0)
        if have and bd > 0.34 and bage < 1.0:
            done = True
        if done:
            mem['goal'] = None
            mem['side'] = 0.0
            if have and bage < 5.0:
                go('approach')
                st = 'approach'
                el = 0.0
            else:
                to_search()
                st = mem['st']
                el = 0.0
        else:
            if abs(gb) > 0.40:
                return emit('l' if gb > 0.0 else 'r', 0.45)
            return emit('f' if gd < 0.30 else 'F', 0.45)

    # ---------------------------------------------------------------- search
    if st == 'search':
        if have and bage < 1.0:
            mem['rot'] = 0.0
            go('approach')
            st = 'approach'
            el = 0.0
        else:
            if t < mem['walk']:
                return emit('F', 0.40)
            rev = mem['rot'] / _TWOPI
            if rev > 3.2:
                mem['rot'] = 0.0
                mem['walk'] = t + 2.0
                mem['spin'] = -mem['spin']
                return emit('F', 0.40)
            if rev < 1.1:
                hd = 0.42
            elif rev < 2.15:
                hd = 0.30
            else:
                hd = 0.56
            return emit('l' if mem['spin'] > 0.0 else 'r', hd)

    # -------------------------------------------------------------- approach
    if st == 'approach':
        if (not have) or bage > 7.0:
            to_search()
            return emit('s', 0.45)
        hd = _c(math.atan2(0.17, max(bd, 0.15)) + 0.03, 0.18, 0.56)
        if rolling and bd > 0.30:
            return emit('s', hd)
        if bf < 0.34 and abs(bl) < 0.13:
            if bage < 1.6:
                go('fine')
                st = 'fine'
                el = 0.0
            else:
                go('look')
                st = 'look'
                el = 0.0
        else:
            if bf > 0.10:
                brg = math.atan2(bl - tl, bf)
            else:
                brg = math.atan2(bl if abs(bl) > 1e-6 else 1e-6, bf)
            if abs(brg) > 0.24:
                return emit('l' if brg > 0.0 else 'r', hd)
            return emit('F' if bd > 0.48 else 'f', hd)

    # ------------------------------------------------------------------ look
    if st == 'look':
        if have and bage < 0.7:
            go('fine')
            st = 'fine'
            el = 0.0
        elif el > 1.4:
            if have and bage < 3.0:
                go('fine')
                st = 'fine'
                el = 0.0
            else:
                to_search()
                return emit('s', 0.45)
        else:
            return emit('s', 0.50)

    # ------------------------------------------------------------------ fine
    if st == 'fine':
        if (not have) or bage > 14.0:
            to_search()
            return emit('s', 0.45)
        if bf > 0.44 or bd > 0.52:
            go('approach')
            return emit('f', 0.45)
        if rolling and bd > 0.12:
            return emit('s', 0.50)
        hd = 0.58 if bf > 0.185 else 0.0
        errl = bl - tl
        cand = 'l' if errl > 0.0 else 'r'
        pbf, pbl = pred(cand, bf, bl)
        arc_good = (abs(pbl - tl) < abs(errl) - 0.0015) and (pbf > 0.050)
        if bf > 0.105:
            if abs(errl) > 0.008 and arc_good:
                return emit(cand, hd)
            return emit('f', hd)
        if abs(errl) <= 0.021 and bf >= 0.050:
            go('settle')
            st = 'settle'
            el = 0.0
        elif arc_good and bf > 0.062:
            return emit(cand, hd)
        elif bf < 0.050 and el < 6.0 and mem['vb'] > 0.012:
            return emit('b', 0.0)
        else:
            mem['goal'] = None
            mem['ti'] += 1
            go('retreat')
            return emit('s', 0.45)

    # ---------------------------------------------------------------- settle
    if st == 'settle':
        hdn = obs.get('head_down')
        hdn = 0.0 if hdn is None else float(hdn)
        if rolling and el < 2.0:
            return emit('s', 0.0)
        ready = (hdn <= 0.09) or (el > 2.2)
        if el >= 0.8 and ready:
            inb = have and (0.044 <= bf <= 0.114) and (abs(bl - tl) <= 0.026)
            force = (mem['nset'] >= 2) or (t > 50.0 and mem['kicks'] == 0)
            if inb or force:
                foot = 'left' if tl > 0.0 else 'right'
                if have and abs(bl) > 0.008:
                    foot = 'left' if bl > 0.0 else 'right'
                mem['kicks'] += 1
                mem['t_kick'] = t
                mem['pre'] = (mem['bx'], mem['by']) if have else None
                mem['nset'] = 0
                mem['st'] = 'post'
                mem['t_st'] = t
                return emit('s', 0.0, foot)
            mem['nset'] += 1
            go('fine')
            return emit('s', 0.0)
        if el > 3.5:
            mem['nset'] += 1
            go('fine')
            return emit('s', 0.0)
        return emit('s', 0.0)

    # -------------------------------------------------------------- fallback
    to_search()
    return emit('l' if mem['spin'] > 0.0 else 'r', 0.42)
