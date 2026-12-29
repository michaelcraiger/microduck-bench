import math

WALK = 0.30          # commands below ~0.22 produce no motion at all
TURNV = 0.18         # the gait only turns if it is also stepping forward
TURNW = 1.45
F_TGTS = (0.080, 0.070, 0.092)
L_TGTS = (0.042, 0.056, 0.032)


def _c(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _wrap(a):
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


def act(obs, mem):
    t = obs.get('time_s')
    t = 0.0 if t is None else float(t)
    x = obs.get('x_m')
    x = 0.0 if x is None else float(x)
    y = obs.get('y_m')
    y = 0.0 if y is None else float(y)
    yaw = obs.get('yaw_rad')
    yaw = 0.0 if yaw is None else float(yaw)

    # ------------------------------------------------------------------ init
    if 'st' not in mem:
        mem['st'] = 'search'
        mem['stt'] = 0
        mem['tick'] = 0
        mem['mt'] = 0.0          # accumulated motion time (the real budget)
        mem['head'] = 0.0
        mem['spin'] = 1.0
        mem['yu'] = 0.0
        mem['ypr'] = yaw
        mem['hist'] = []
        mem['bw'] = None         # filtered ball position in world frame
        mem['conf'] = 0
        mem['bt'] = -99.0
        mem['cand'] = None
        mem['badn'] = 0
        mem['att'] = 0
        mem['coast'] = 0.05      # distance still covered after "stop"
        mem['foot'] = None
        mem['fix'] = 0
        mem['cyc'] = 0
        mem['rev'] = 0.0
        mem['kick_t'] = -99.0
        mem['tdir'] = 1.0
        mem['sbf'] = None
        mem['from_drive'] = False
        mem['esc'] = 0

    mem['tick'] += 1
    mem['stt'] += 1

    # ------------------------------------------------------- pose bookkeeping
    mem['yu'] += _wrap(yaw - mem['ypr'])
    mem['ypr'] = yaw
    mem['hist'].append((t, mem['yu'], x, y))
    if len(mem['hist']) > 30:
        mem['hist'].pop(0)

    def prog(win):
        """(distance, |yaw change|) over the last `win` seconds."""
        h = mem['hist']
        if len(h) < 3:
            return (9.9, 9.9)
        t1, y1, x1, yy1 = h[-1]
        for it in h:
            if t1 - it[0] <= win + 1e-9:
                if t1 - it[0] < 0.5 * win:
                    return (9.9, 9.9)
                return (math.hypot(x1 - it[2], yy1 - it[3]), abs(y1 - it[1]))
        return (9.9, 9.9)

    # ------------------------------------------------------------ ball filter
    vis = bool(obs.get('ball_visible'))
    rf = obs.get('ball_forward_m')
    rl = obs.get('ball_left_m')
    rage = obs.get('ball_age_s')
    spd = obs.get('ball_speed_mps')
    cy = math.cos(yaw)
    sy = math.sin(yaw)

    if vis and rf is not None and rl is not None and (rage is None or rage < 0.4):
        rr = math.hypot(rf, rl)
        if 0.015 < rr < 1.80:                      # reject wild projections
            wx = x + rf * cy - rl * sy
            wy = y + rf * sy + rl * cy
            if mem['bw'] is None or mem['conf'] <= 0:
                mem['bw'] = (wx, wy)
                mem['conf'] = 1
                mem['bt'] = t
                mem['badn'] = 0
                mem['cand'] = None
            else:
                dd = math.hypot(wx - mem['bw'][0], wy - mem['bw'][1])
                if dd < 0.28:
                    mem['bw'] = (mem['bw'][0] + 0.5 * (wx - mem['bw'][0]),
                                 mem['bw'][1] + 0.5 * (wy - mem['bw'][1]))
                    mem['conf'] = min(4, mem['conf'] + 1)
                    mem['bt'] = t
                    mem['badn'] = 0
                    mem['cand'] = None
                else:
                    # outlier: only believe it if it repeats
                    if (mem['cand'] is not None and
                            math.hypot(wx - mem['cand'][0],
                                       wy - mem['cand'][1]) < 0.25):
                        mem['badn'] += 1
                    else:
                        mem['badn'] = 1
                    mem['cand'] = (wx, wy)
                    if mem['badn'] >= 2 or (t - mem['bt']) > 5.0:
                        mem['bw'] = (wx, wy)
                        mem['conf'] = 1
                        mem['bt'] = t
                        mem['badn'] = 0
                        mem['cand'] = None

    have = mem['bw'] is not None
    if have:
        ddx = mem['bw'][0] - x
        ddy = mem['bw'][1] - y
        bf = ddx * cy + ddy * sy
        bl = -ddx * sy + ddy * cy
        bd = math.hypot(bf, bl)
        bage = t - mem['bt']
    else:
        bf = bl = bd = None
        bage = 99.0

    # ---------------------------------------------------------------- helpers
    def out(vx, wz, hd, kick=None):
        vx = float(vx)
        wz = float(wz)
        if abs(vx) < 0.05:
            vx = 0.0
        if abs(wz) < 0.10:
            wz = 0.0
        # the learned gait ignores weak commands: never ask for a dead move
        if vx != 0.0 and abs(vx) < 0.24 and abs(wz) < 0.80:
            vx = 0.24 if vx > 0 else -0.24
        vx = _c(vx, -0.30, 0.30)
        wz = _c(wz, -1.50, 1.50)
        h = mem['head'] + _c(hd - mem['head'], -0.25, 0.25)
        h = _c(h, 0.0, 0.6)
        mem['head'] = h
        if vx != 0.0 or wz != 0.0:
            mem['mt'] += 0.2
        return {'vx': vx, 'wz': wz, 'head_down': h, 'kick': kick}

    def go(s):
        mem['st'] = s
        mem['stt'] = 0

    def head_for(dd):
        if dd is None:
            return 0.35
        return _c(math.atan2(0.185, max(dd, 0.07)), 0.08, 0.60)

    def lose():
        if have and bl is not None:
            mem['spin'] = 1.0 if bl >= 0.0 else -1.0
        mem['bw'] = None
        mem['conf'] = 0
        mem['cand'] = None
        mem['badn'] = 0
        mem['rev'] = mem['yu']
        mem['esc'] = 0
        go('search')
        return out(TURNV, mem['spin'] * 1.5, 0.40)

    def targets():
        i = mem['att'] % 3
        sg = 1.0 if mem['foot'] != 'right' else -1.0
        return F_TGTS[i], sg * L_TGTS[i]

    def aim_angle(L):
        """left turn (rad) that puts the ball at lateral offset L."""
        R = max(bd, 1e-3)
        return math.atan2(bl, bf) - math.asin(_c(L / R, -0.98, 0.98))

    st = mem['st']

    # ------------------------------------------------- kick is being executed
    if obs.get('kicking'):
        mem['mt'] += 0.2
        mem['kick_t'] = t
        if st != 'kickwait':
            go('kickwait')
        return out(0.0, 0.0, 0.0)

    # --------------------------------------- near the budget: take the shot
    if (mem['mt'] > 54.0 and have and st not in ('kickwait', 'settle', 'post')
            and 0.02 <= bf <= 0.18 and abs(bl) <= 0.14):
        mem['cyc'] = 9
        go('settle')
        return out(0.0, 0.0, 0.0)

    # =======================================================================
    # SEARCH - arc-turn (a pure spin does nothing) with a head sweep
    # =======================================================================
    if st == 'search':
        if have and bage < 2.0 and bd < 1.7:
            mem['foot'] = None
            mem['fix'] = 0
            mem['cyc'] = 0
            go('approach')
            return out(WALK, 0.0, head_for(bd))
        dp, dyw = prog(2.0)
        if dyw < 0.30 and mem['stt'] > 12:
            mem['esc'] = min(2, mem['esc'] + 1)
        if abs(mem['yu'] - mem['rev']) > 7.0:
            mem['rev'] = mem['yu']
            mem['spin'] = -mem['spin']
            go('reloc')
            return out(WALK, 0.0, 0.35)
        k = mem['stt'] % 16
        sweep = 0.26 + 0.26 * ((k / 8.0) if k <= 8 else ((16 - k) / 8.0))
        return out(TURNV + 0.06 * mem['esc'], mem['spin'] * 1.5, sweep)

    if st == 'reloc':
        if have and bage < 2.0 and bd < 1.7:
            mem['foot'] = None
            go('approach')
            return out(WALK, 0.0, head_for(bd))
        if mem['stt'] >= 8:
            mem['rev'] = mem['yu']
            go('search')
            return out(TURNV, mem['spin'] * 1.5, 0.35)
        return out(WALK, 0.0, 0.35)

    # =======================================================================
    # APPROACH - walk at the ball until ~0.5 m
    # =======================================================================
    if st == 'approach':
        if not have:
            return lose()
        if bage > 4.5 and bd > 0.28:
            return lose()                      # should have re-seen it by now
        if bd <= 0.50:
            mem['sbf'] = None
            go('aim')
            return out(0.0, 0.0, head_for(bd))
        dp, dyw = prog(2.5)
        if dp < 0.035 and mem['stt'] > 14:     # stuck: wiggle out
            mem['stt'] = 0
            return out(TURNV, mem['spin'] * 1.5, head_for(bd))
        e = math.atan2(bl, bf)
        hd = head_for(bd)
        if bage > 1.5:
            hd = _c(hd + 0.10 * math.sin(mem['tick'] * 0.8), 0.06, 0.60)
        if abs(e) > 0.35:
            return out(TURNV, 1.5 if e > 0 else -1.5, hd)
        return out(WALK, _c(2.2 * e, -1.0, 1.0), hd)

    # =======================================================================
    # AIM - stand still, get a fresh look, plan turn + straight run-in
    # =======================================================================
    if st == 'aim':
        if not have:
            return lose()
        hd = head_for(bd)
        if mem['stt'] <= 3:
            return out(0.0, 0.0, hd)
        if spd is not None and spd > 0.06 and mem['stt'] < 20:
            return out(0.0, 0.0, hd)           # ball still rolling
        if bage > 1.0 and mem['stt'] < 14:     # hunt for a fresh sighting
            k = mem['stt'] % 8
            return out(0.0, 0.0, _c(hd + (0.11 if k < 4 else -0.11), 0.05, 0.60))
        if bd > 0.62:
            go('approach')
            return out(WALK, 0.0, hd)

        if mem['foot'] is None:
            mem['foot'] = 'left' if bl >= -0.005 else 'right'
        F, L = targets()
        th = aim_angle(L)
        mem['cyc'] += 1
        free = (mem['cyc'] < 7 and mem['fix'] < 5)

        if free and abs(th) > 0.045:
            if abs(th) < 0.6:
                mem['fix'] += 1
            mem['tdir'] = 1.0 if th > 0 else -1.0
            go('turn')
            return out(TURNV, mem['tdir'] * TURNW, hd)

        s = math.sqrt(max(bd * bd - L * L, 1e-6)) - F
        if s > mem['coast'] + 0.025:
            go('drive')
            return out(WALK, 0.0, 0.60)
        if bf < 0.030:
            go('backup')
            return out(-0.30, 0.0, 0.45)
        go('settle')
        return out(0.0, 0.0, 0.0)

    # ---------------------------- closed-loop turn until the bearing is right
    if st == 'turn':
        if not have:
            return lose()
        F, L = targets()
        th = aim_angle(L)
        d_ = mem['tdir']
        if th * d_ <= 0.01 or mem['stt'] > 18 or bf < 0.08:
            go('aim')
            return out(0.0, 0.0, head_for(bd))
        return out(TURNV, d_ * TURNW, head_for(bd))

    # ------------------- straight run-in (keeps the lateral offset constant)
    if st == 'drive':
        if not have:
            return lose()
        F, L = targets()
        rem = bf - F - mem['coast']
        if rem <= 0.0 or mem['stt'] > 45 or bf < 0.02:
            mem['sbf'] = bf
            mem['from_drive'] = True
            go('settle')
            return out(0.0, 0.0, 0.0)
        if (abs(bl - L) > 0.055 or abs(bl) > 0.15) and rem > 0.13 \
                and mem['cyc'] < 7 and mem['fix'] < 5:
            go('aim')
            return out(0.0, 0.0, head_for(bd))
        hd = 0.60 if bf < 0.45 else head_for(bd)
        return out(0.30 if rem > 0.18 else 0.26, 0.0, hd)

    if st == 'backup':
        if mem['stt'] <= 6:
            return out(-0.30, 0.0, 0.45)
        go('aim')
        return out(0.0, 0.0, 0.45)

    # =======================================================================
    # SETTLE - stop, level the head, then kick
    # =======================================================================
    if st == 'settle':
        if mem['stt'] <= 7:
            return out(0.0, 0.0, 0.0)
        if mem['stt'] == 8 and mem['from_drive'] and have and mem['sbf'] is not None:
            mem['coast'] = _c(0.6 * mem['coast'] + 0.4 * (mem['sbf'] - bf),
                              0.0, 0.13)
            mem['from_drive'] = False
            mem['sbf'] = None
        if spd is not None and spd > 0.05 and mem['stt'] < 24:
            return out(0.0, 0.0, 0.0)          # must kick a still ball
        if not have:
            return lose()

        lat = abs(bl)
        okf = (0.042 <= bf <= 0.120)
        okl = (0.012 <= lat <= 0.088)
        lax = (mem['mt'] > 42.0) or (mem['cyc'] >= 7) or (mem['fix'] >= 5)

        if (okf and okl) or (lax and 0.015 <= bf <= 0.17 and lat <= 0.13):
            foot = 'left' if bl >= 0.0 else 'right'
            mem['kick_t'] = t
            mem['att'] += 1
            mem['mt'] += 0.2
            go('kickwait')
            return out(0.0, 0.0, 0.0, foot)

        if bf < 0.035:
            go('backup')
            return out(-0.30, 0.0, 0.45)
        go('aim')
        return out(0.0, 0.0, head_for(bd))

    # ------------------------------------------------------- 3 s of kicking
    if st == 'kickwait':
        if t - mem['kick_t'] < 3.3:
            mem['mt'] += 0.2
            return out(0.0, 0.0, 0.0)
        mem['conf'] = 0            # ball may have moved: trust the next sighting
        mem['cand'] = None
        mem['badn'] = 0
        mem['foot'] = None
        mem['fix'] = 0
        mem['cyc'] = 0
        go('post')
        return out(0.0, 0.0, 0.45)

    # --------------------------------- back off, re-acquire, try again
    if st == 'post':
        if mem['stt'] <= 9:
            return out(-0.30, 0.0, 0.42)
        if mem['stt'] <= 18 and not (vis or bage < 1.0):
            k = mem['stt'] % 8
            return out(0.0, 0.0, 0.22 + (0.28 if k < 4 else 0.0))
        if have and bage < 3.0 and bd < 1.7:
            go('approach')
            return out(WALK, 0.0, head_for(bd))
        return lose()

    return lose()
