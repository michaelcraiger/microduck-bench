import math

_TWO_PI = 6.283185307179586

# Motion primitives (vx, wz).  Only these are ever emitted, and each one is
# held for a committed number of ticks: the learned gait ignores commands that
# change every tick (observed: 16 s of L/f alternation produced zero motion).
_PRIM = {
    'S': (0.0, 0.0),
    'F': (0.25, 0.0),
    'f': (0.14, 0.0),
    'L': (0.12, 1.45),
    'R': (0.12, -1.45),
    'B': (-0.22, 0.0),
}
_MOVE = ('F', 'f', 'L', 'R', 'B')

# Ball position in the trunk frame wanted at the instant of the kick.
# (0.085, 0.045) reproduces both observed successful kicks; retries vary it.
_TGT = ((0.085, 0.045), (0.075, 0.055), (0.095, 0.035), (0.082, 0.065))


def _c(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _wrap(a):
    return (a + math.pi) % _TWO_PI - math.pi


def _fl(v, d=0.0):
    return d if v is None else float(v)


def act(obs, mem):
    t = _fl(obs.get('time_s'))
    x = _fl(obs.get('x_m'))
    y = _fl(obs.get('y_m'))
    yaw = _fl(obs.get('yaw_rad'))
    kicking = bool(obs.get('kicking'))

    # ------------------------------------------------------------------ init
    if 'init' not in mem:
        mem['init'] = 1
        mem['st'] = 'start'
        mem['t_st'] = t
        mem['tp'] = t
        mem['xp'] = x
        mem['yp'] = y
        mem['yawp'] = yaw
        mem['lp'] = 'S'          # last primitive actually emitted
        mem['hp'] = 'S'          # held primitive
        mem['hu'] = -1.0         # hold-until time
        mem['hhd'] = 0.42
        mem['om'] = 0.60         # measured yaw rate of an arc turn [rad/s]
        mem['vs'] = 0.13         # measured speed of 'f' [m/s]
        mem['vF'] = 0.20         # measured speed of 'F' [m/s]
        mem['bx'] = None         # ball estimate, world frame
        mem['by'] = None
        mem['tball'] = -99.0
        mem['cx'] = None         # candidate (for confirmed jumps)
        mem['cy'] = None
        mem['ct'] = -99.0
        mem['side'] = 0.0
        mem['ti'] = 0            # which target offset
        mem['kicks'] = 0
        mem['t_kick'] = -99.0
        mem['nset'] = 0
        mem['look'] = 0
        mem['aimn'] = 0
        mem['spin'] = 1.0
        mem['rot'] = 0.0
        mem['walk_u'] = -1.0
        mem['mv_t'] = 0.0        # commanded-motion time in current window
        mem['mv_d'] = 0.0        # displacement in current window
        mem['mv_a'] = 0.0        # yaw travelled in current window
        mem['esc'] = 0.0
        mem['escn'] = 0

    # -------------------------------------------------------------- odometry
    dt = t - mem['tp']
    if dt <= 1e-3 or dt > 1.0:
        dt = 0.2
    yawp = mem['yawp']
    dx = x - mem['xp']
    dy = y - mem['yp']
    dyaw = _wrap(yaw - yawp)
    disp = math.hypot(dx, dy)
    fwd = dx * math.cos(yawp) + dy * math.sin(yawp)
    mem['tp'] = t
    mem['xp'] = x
    mem['yp'] = y
    mem['yawp'] = yaw
    mem['rot'] += abs(dyaw)

    # ------------------------------------------------------- kick in progress
    if kicking:
        mem['hu'] = -1.0
        mem['lp'] = 'S'
        mem['mv_t'] = 0.0
        mem['mv_d'] = 0.0
        mem['mv_a'] = 0.0
        mem['st'] = 'post'
        mem['t_st'] = t
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    # ------------------------------------------------ online gait identification
    lp = mem['lp']
    if (t - mem['t_kick']) > 3.6:
        if lp == 'L' or lp == 'R':
            w = abs(dyaw) / dt
            if w > 0.08:
                mem['om'] = _c(0.85 * mem['om'] + 0.15 * w, 0.20, 1.30)
        elif lp == 'f' and fwd > 0.0:
            mem['vs'] = _c(0.8 * mem['vs'] + 0.2 * (fwd / dt), 0.05, 0.30)
        elif lp == 'F' and fwd > 0.0:
            mem['vF'] = _c(0.8 * mem['vF'] + 0.2 * (fwd / dt), 0.05, 0.35)
    om = max(mem['om'], 0.20)
    vs = max(mem['vs'], 0.06)
    vF = max(mem['vF'], 0.08)

    # ------------------------------------------------------- stall detection
    stuck = False
    if mem['esc'] <= 0.0:
        if lp in _MOVE:
            mem['mv_t'] += dt
            mem['mv_d'] += disp
            mem['mv_a'] += abs(dyaw)
        if mem['mv_t'] >= 2.0:
            if mem['mv_d'] < 0.05 and mem['mv_a'] < 0.35:
                stuck = True
            mem['mv_t'] = 0.0
            mem['mv_d'] = 0.0
            mem['mv_a'] = 0.0

    # --------------------------------------------------------- ball sightings
    bfo = obs.get('ball_forward_m')
    blo = obs.get('ball_left_m')
    age_o = obs.get('ball_age_s')
    spd = _fl(obs.get('ball_speed_mps'), 0.0)
    vis = bool(obs.get('ball_visible'))
    sighted = (bfo is not None and blo is not None and age_o is not None
               and ((vis and float(age_o) <= 0.35) or float(age_o) <= 0.05))

    if sighted:
        bfo = float(bfo)
        blo = float(blo)
        do = math.hypot(bfo, blo)
        if 0.04 <= do <= 1.80:
            cy_ = math.cos(yaw)
            sy_ = math.sin(yaw)
            wx = x + cy_ * bfo - sy_ * blo
            wy = y + sy_ * bfo + cy_ * blo
            if mem['bx'] is None:
                if do <= 1.35:
                    mem['bx'] = wx
                    mem['by'] = wy
                    mem['tball'] = t
                    mem['look'] = 0
            else:
                jump = math.hypot(wx - mem['bx'], wy - mem['by'])
                gate = 0.28 if do > 0.20 else 0.15
                relaxed = ((t - mem['t_kick']) < 6.0) or \
                          ((t - mem['tball']) > 4.0)
                if jump <= gate or (relaxed and do <= 1.35):
                    if (t - mem['tball']) > 1.2:
                        mem['bx'] = wx
                        mem['by'] = wy
                    else:
                        mem['bx'] = 0.55 * mem['bx'] + 0.45 * wx
                        mem['by'] = 0.55 * mem['by'] + 0.45 * wy
                    mem['tball'] = t
                    mem['cx'] = None
                    mem['look'] = 0
                else:
                    # big jump: only believe it after two agreeing sightings
                    if (mem['cx'] is not None and (t - mem['ct']) < 1.2 and
                            math.hypot(wx - mem['cx'], wy - mem['cy']) < 0.22):
                        mem['bx'] = wx
                        mem['by'] = wy
                        mem['tball'] = t
                        mem['cx'] = None
                        mem['look'] = 0
                    else:
                        mem['cx'] = wx
                        mem['cy'] = wy
                        mem['ct'] = t

    have = mem['bx'] is not None
    if have:
        cy_ = math.cos(yaw)
        sy_ = math.sin(yaw)
        rx = mem['bx'] - x
        ry = mem['by'] - y
        bf = cy_ * rx + sy_ * ry
        bl = -sy_ * rx + cy_ * ry
        bd = math.hypot(bf, bl)
        bage = t - mem['tball']
    else:
        bf = 0.0
        bl = 0.0
        bd = 9.0
        bage = 99.0
    rolling = (spd > 0.15 and age_o is not None and float(age_o) < 0.8)

    # ---------------------------------------------------------------- output
    def emit(p, hd, kick=None):
        vx, wz = _PRIM[p]
        if kick is not None:
            vx = 0.0
            wz = 0.0
            mem['lp'] = 'S'
        else:
            mem['lp'] = p
        return {'vx': float(vx), 'wz': float(wz),
                'head_down': float(_c(hd, 0.0, 0.6)), 'kick': kick}

    def hold(p, dur, hd):
        mem['hp'] = p
        mem['hu'] = t + max(dur, 0.19)
        mem['hhd'] = hd
        return emit(p, hd)

    def go(s):
        if mem['st'] != s:
            mem['st'] = s
            mem['t_st'] = t
            mem['hu'] = -1.0

    # ------------------------------------------------------- escape a stall
    if stuck:
        mem['esc'] = t
        mem['escn'] += 1
        mem['hu'] = -1.0
    if mem['esc'] > 0.0:
        e = t - mem['esc']
        turn = 'L' if (mem['escn'] % 2 == 1) else 'R'
        if e < 1.2:
            return emit('B', 0.30)
        if e < 2.9:
            return emit(turn, 0.40)
        if e < 3.9:
            return emit('F', 0.40)
        mem['esc'] = 0.0
        mem['mv_t'] = 0.0
        mem['mv_d'] = 0.0
        mem['mv_a'] = 0.0
        mem['rot'] = 0.0
        mem['nset'] = 0
        mem['aimn'] = 0
        go('approach' if (have and bage < 6.0) else 'search')

    # ------------------------------------------------- honour a committed burst
    if t < mem['hu']:
        p = mem['hp']
        abort = False
        if p in ('F', 'f') and have and bd < 0.32 and bf < 0.125:
            abort = True
        elif p in ('L', 'R') and have and bd < 0.12:
            abort = True
        if not abort:
            return emit(p, mem['hhd'])
        mem['hu'] = -1.0

    # ------------------------------------------------------- kick geometry
    if mem['side'] == 0.0 and have and bd < 0.75 and bage < 3.0:
        mem['side'] = 1.0 if bl >= -0.005 else -1.0
    sd = mem['side']
    if sd == 0.0:
        sd = 1.0 if (have and bl >= 0.0) else -1.0
    tlat = _TGT[mem['ti'] % len(_TGT)][1]
    tl = tlat * sd

    # late in the run, take whatever shot exists rather than none
    if (t > 50.0 and mem['kicks'] == 0 and have and bage < 12.0
            and bf < 0.34 and abs(bl) < 0.16 and mem['st'] not in
            ('aim', 'settle', 'post')):
        go('aim')
    if (t > 54.0 and mem['kicks'] == 0 and have and 0.03 < bf < 0.17
            and mem['st'] != 'settle'):
        go('settle')

    # --------------------------------------------------------- state machine
    for _ in range(6):
        st = mem['st']
        el = t - mem['t_st']

        # never let a state trap us (killed earlier versions)
        if el > 15.0 and st not in ('search', 'post'):
            mem['rot'] = 0.0
            mem['nset'] = 0
            mem['aimn'] = 0
            go('retreat')
            continue

        if st == 'start':
            if el < 0.6:
                return emit('S', 0.42)
            go('search')
            continue

        # ---------------------------------------------------------- post-kick
        if st == 'post':
            if el < 1.1:
                return emit('S', 0.25)
            # a successful kick ends the episode, so assume this one failed
            mem['ti'] += 1
            mem['side'] = 0.0
            mem['nset'] = 0
            mem['aimn'] = 0
            mem['look'] = 0
            go('retreat')
            continue

        # ----------------------------------------------------------- retreat
        if st == 'retreat':
            if el < 1.6:
                return hold('B', 0.5, 0.32)
            mem['rot'] = 0.0
            if have and bage < 6.0 and bd < 1.4:
                go('approach')
            else:
                go('search')
            continue

        # ------------------------------------------------------------ search
        if st == 'search':
            if have and bage < 2.0 and bd < 1.6:
                mem['rot'] = 0.0
                go('aim' if bf < 0.34 and abs(bl) < 0.22 else 'approach')
                continue
            if have and bage < 10.0 and bd < 0.30:
                go('aim')
                continue
            if t < mem['walk_u']:
                return hold('F', 0.4, 0.40)
            rev = mem['rot'] / _TWO_PI
            if rev > 2.4:
                mem['rot'] = 0.0
                mem['walk_u'] = t + 2.0
                mem['spin'] = -mem['spin']
                return hold('F', 0.5, 0.40)
            hd = (0.40, 0.54, 0.28)[int(rev) % 3]
            return hold('L' if mem['spin'] > 0.0 else 'R', 0.8, hd)

        # ---------------------------------------------------------- approach
        if st == 'approach':
            if (not have) or bage > 9.0:
                mem['rot'] = 0.0
                go('search')
                continue
            hd = _c(math.atan2(0.20, max(bd, 0.12)), 0.18, 0.58)
            if rolling and bd > 0.25:
                return hold('S', 0.6, hd)
            if bf < 0.33 and abs(bl) < 0.22:
                mem['aimn'] = 0
                go('aim')
                continue
            if bf > 0.16:
                brg = math.atan2(bl - tl, bf)
            else:
                brg = math.atan2(bl if abs(bl) > 1e-6 else 1e-6, bf)
            if abs(brg) > 0.25:
                dur = _c(0.85 * abs(brg) / om, 0.2, 1.2)
                return hold('L' if brg > 0.0 else 'R', dur, hd)
            step = max(bd - 0.28, 0.05)
            if bd > 0.55:
                return hold('F', _c(step / vF, 0.4, 1.2), hd)
            return hold('f', _c(step / vs, 0.3, 0.9), hd)

        # --------------------------------------------------------------- aim
        if st == 'aim':
            if (not have) or bage > 14.0:
                mem['rot'] = 0.0
                go('search')
                continue
            if bf > 0.44 or bd > 0.48:
                go('approach')
                continue
            if rolling and bd > 0.15:
                return hold('S', 0.8, 0.45)
            hd = 0.0 if bf < 0.195 else _c(math.atan2(0.19, max(bf, 0.1)),
                                           0.25, 0.58)
            err = bl - tl
            # take a still look before committing to the blind final drive
            if bf > 0.21 and bage > 1.5 and mem['look'] < 2:
                mem['look'] += 1
                return hold('S', 0.6, hd)
            if bf <= 0.125:
                mem['look'] = 0
                go('settle')
                continue
            if bf < 0.155 and abs(err) > 0.060:
                mem['aimn'] += 1
                if mem['aimn'] > 3:
                    go('retreat')
                    continue
                return hold('B', 1.0, 0.30)
            tol = max(0.020, 0.085 * bf)
            if abs(err) > tol and bf > 0.155:
                dth = math.atan2(err, max(bf, 0.08))
                dur = _c(0.7 * abs(dth) / om, 0.2, 0.8)
                return hold('L' if err > 0.0 else 'R', dur, hd)
            rem = max(bf - 0.098, 0.02)
            return hold('f', _c(rem / vs, 0.2, 0.7), hd)

        # ------------------------------------------------------------ settle
        if st == 'settle':
            hdn = _fl(obs.get('head_down'), 0.0)
            if el < 1.2 or (hdn > 0.10 and el < 2.6):
                return emit('S', 0.0)
            inbox = have and (0.035 <= bf <= 0.135) and \
                (0.010 <= bl * (1.0 if tl >= 0.0 else -1.0) <= 0.095)
            forced = (mem['nset'] >= 2) or (t > 50.0 and mem['kicks'] == 0)
            if (not inbox) and (not forced):
                mem['nset'] += 1
                mem['look'] = 0
                go('aim')
                continue
            if have and abs(bl) >= 0.012:
                foot = 'left' if bl > 0.0 else 'right'
            else:
                foot = 'left' if tl >= 0.0 else 'right'
            mem['kicks'] += 1
            mem['t_kick'] = t
            mem['nset'] = 0
            mem['st'] = 'post'
            mem['t_st'] = t
            mem['hu'] = -1.0
            return emit('S', 0.0, foot)

        # unknown state
        mem['rot'] = 0.0
        go('search')

    return hold('S', 0.2, 0.40)
