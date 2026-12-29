import math

# ---------------------------------------------------------------- constants
# Evidence from the traces: every kick that was actually fired connected and
# moved the ball ~0.31 m, with the ball (trunk frame) at bf 0.09-0.12 and
# bl between -0.02 and +0.11.  So the connection window is WIDE; the thing
# that lost episodes was never firing a kick at all (endless re-positioning,
# stalls, lost ball).  This version therefore aims at the middle of that
# measured window and fires as soon as it is anywhere inside it.
#
# per-attempt kick pose plan: (ball_forward target, ball_left target, foot)
PLAN = ((0.092, 0.070, 'left'),
        (0.090, 0.108, 'left'),
        (0.088, 0.038, 'left'),
        (0.092, -0.072, 'right'),
        (0.104, 0.085, 'left'),
        (0.082, 0.055, 'left'))

F_LO, F_HI = 0.040, 0.150       # accepted forward range, trunk frame
LAT_MAX = 0.130                 # accepted |sideways| offset
MOVING = ('search', 'relocate', 'drive', 'backoff', 'post', 'recover')


def _c(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _wrap(a):
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


def act(obs, mem):
    def num(k, d=0.0):
        v = obs.get(k)
        if v is None:
            return d
        try:
            return float(v)
        except (TypeError, ValueError):
            return d

    t = num('time_s')
    x = num('x_m')
    y = num('y_m')
    yaw = num('yaw_rad')

    # ------------------------------------------------------------------ init
    if 'st' not in mem:
        mem['st'] = 'search'
        mem['stt'] = 0
        mem['mt'] = 0.0           # motion time spent (standing is free)
        mem['mv'] = 0             # consecutive ticks commanding motion
        mem['pvx'] = 0.0
        mem['head'] = 0.30
        mem['spin'] = 1.0
        mem['yu'] = 0.0
        mem['yprev'] = yaw
        mem['hist'] = []
        mem['bw'] = None          # gated ball estimate, world frame
        mem['bt'] = -99.0
        mem['sx'] = x
        mem['sy'] = y
        mem['cand'] = None
        mem['outn'] = 0
        mem['rev'] = 0.0
        mem['reloc_n'] = 0
        mem['att'] = 0
        mem['cycles'] = 0
        mem['relooks'] = 0
        mem['coast'] = 0.045
        mem['sbf'] = None
        mem['yawlock'] = None
        mem['kick_t'] = -99.0
        mem['foot'] = 'left'

    mem['stt'] += 1

    # --------------------------------------------------------- pose tracking
    mem['yu'] += _wrap(yaw - mem['yprev'])
    mem['yprev'] = yaw
    mem['hist'].append((t, x, y, mem['yu']))
    if len(mem['hist']) > 30:
        mem['hist'].pop(0)

    def prog(win):
        """(distance travelled, |yaw change|) over the last `win` seconds."""
        h = mem['hist']
        if len(h) < 4:
            return (9.9, 9.9)
        t1, x1, y1, a1 = h[-1]
        for it in h:
            if t1 - it[0] <= win + 1e-9:
                if t1 - it[0] < 0.5 * win:
                    return (9.9, 9.9)
                return (math.hypot(x1 - it[1], y1 - it[2]), abs(a1 - it[3]))
        return (9.9, 9.9)

    # ------------------------------------------- ball estimate (world, gated)
    # Close to the ball the raw reading sometimes jumps half a metre
    # (beak occlusion / bad projection); those readings must never be allowed
    # to destroy a good estimate just before a kick.
    vis = bool(obs.get('ball_visible'))
    rf = obs.get('ball_forward_m')
    rl = obs.get('ball_left_m')
    rage = obs.get('ball_age_s')
    spd = obs.get('ball_speed_mps')
    cy = math.cos(yaw)
    sny = math.sin(yaw)

    fresh = False
    if vis and rf is not None and rl is not None and (rage is None or float(rage) <= 0.45):
        try:
            rfv = float(rf)
            rlv = float(rl)
        except (TypeError, ValueError):
            rfv = rlv = None
        if rfv is not None:
            rr = math.hypot(rfv, rlv)
            if rfv > 0.01 and 0.04 < rr < 1.80:
                wx = x + rfv * cy - rlv * sny
                wy = y + rfv * sny + rlv * cy
                ok = False
                if mem['bw'] is None:
                    ok = True
                else:
                    er = math.hypot(mem['bw'][0] - x, mem['bw'][1] - y)
                    gate = 0.08 + 0.28 * er
                    dj = math.hypot(wx - mem['bw'][0], wy - mem['bw'][1])
                    if dj <= gate:
                        ok = True
                    elif mem['st'] in ('settle', 'prekick'):
                        ok = False
                    elif (t - mem['bt']) > 5.0:
                        ok = True
                    else:
                        if (mem['cand'] is not None and
                                math.hypot(wx - mem['cand'][0],
                                           wy - mem['cand'][1]) < 0.13):
                            mem['outn'] += 1
                        else:
                            mem['outn'] = 1
                        mem['cand'] = (wx, wy)
                        if mem['outn'] >= 3:
                            ok = True
                if ok:
                    if mem['bw'] is None or (t - mem['bt']) > 1.0:
                        mem['bw'] = (wx, wy)
                    else:
                        mem['bw'] = (mem['bw'][0] + 0.55 * (wx - mem['bw'][0]),
                                     mem['bw'][1] + 0.55 * (wy - mem['bw'][1]))
                    mem['bt'] = t
                    mem['sx'] = x
                    mem['sy'] = y
                    mem['outn'] = 0
                    mem['cand'] = None
                    fresh = True

    have = mem['bw'] is not None
    if have:
        dx = mem['bw'][0] - x
        dy = mem['bw'][1] - y
        bf = dx * cy + dy * sny
        bl = -dx * sny + dy * cy
        bd = math.hypot(bf, bl)
        bage = t - mem['bt']
        drift = math.hypot(x - mem['sx'], y - mem['sy'])
    else:
        bf = bl = 0.0
        bd = 9.9
        bage = 99.0
        drift = 0.0

    # ---------------------------------------------------------------- output
    def out(vx, wz, hd, kick=None):
        vx = float(vx)
        wz = float(wz)
        # the learned gait ignores weak commands: never ask for a dead move
        if abs(vx) < 0.05:
            vx = 0.0
        elif abs(vx) < 0.22:
            vx = 0.22 if vx > 0 else -0.22
        if abs(wz) < 0.12:
            wz = 0.0
        elif abs(wz) < 0.45:
            wz = 0.45 if wz > 0 else -0.45
        vx = _c(vx, -0.30, 0.30)
        wz = _c(wz, -1.50, 1.50)
        # anti-fall: never reverse walking direction without a stop tick
        if mem['pvx'] * vx < -1e-6:
            vx = 0.0
        mem['pvx'] = vx
        h = mem['head'] + _c(hd - mem['head'], -0.30, 0.30)
        h = _c(h, 0.0, 0.6)
        mem['head'] = h
        if vx != 0.0 or wz != 0.0:
            mem['mt'] += 0.2
            mem['mv'] += 1
        else:
            mem['mv'] = 0
        return {'vx': vx, 'wz': wz, 'head_down': h, 'kick': kick}

    def go(s):
        mem['st'] = s
        mem['stt'] = 0

    def head_for(d):
        return _c(math.atan2(0.19, max(d, 0.09)), 0.10, 0.60)

    def lose():
        if have and bd < 2.0:
            mem['spin'] = 1.0 if bl >= 0.0 else -1.0
        mem['bw'] = None
        mem['bt'] = -99.0
        mem['cand'] = None
        mem['outn'] = 0
        mem['rev'] = mem['yu']
        mem['yawlock'] = None
        mem['relooks'] = 0
        go('search')
        return out(0.22, mem['spin'] * 1.40, 0.40)

    def plan():
        i = mem['att'] % len(PLAN)
        return PLAN[i][0], PLAN[i][1], PLAN[i][2]

    st = mem['st']

    # ----------------------------------------------- kick is being executed
    if obs.get('kicking'):
        if st != 'kickwait':
            mem['kick_t'] = t
            go('kickwait')
            st = 'kickwait'
        return out(0.0, 0.0, 0.0)

    # -------------------------------------------- stall / fall-over watchdog
    if st in MOVING and mem['mv'] >= 14:
        dp, dyw = prog(2.4)
        if dp < 0.045 and dyw < 0.25:
            mem['mv'] = 0
            # jammed right next to the ball?  then just kick, it is free
            if have and 0.02 <= bf <= 0.20 and abs(bl) <= 0.16:
                mem['cycles'] = 9
                go('settle')
                st = 'settle'
            elif st != 'recover':
                go('recover')
                st = 'recover'

    # ------------------------------------- running out of budget: take a shot
    if (mem['mt'] > 50.0 and have and bd < 0.28 and bf > 0.015 and
            st in ('drive', 'relook', 'backoff', 'post', 'search', 'relocate')):
        mem['cycles'] = 9
        go('settle')
        st = 'settle'

    # =======================================================================
    # SEARCH - a pure spin does nothing, so turn on a tight arc while the head
    # sweeps the depression band where a ball 0.3-0.9 m away projects.
    # =======================================================================
    if st == 'search':
        if have and bage < 1.5 and bd < 1.7:
            mem['relooks'] = 0
            mem['cycles'] = 0
            mem['yawlock'] = None
            go('drive')
            return out(0.24, 0.0, head_for(bd))
        if abs(mem['yu'] - mem['rev']) > 7.0:
            mem['rev'] = mem['yu']
            mem['spin'] = -mem['spin']
            go('relocate')
            return out(0.0, 0.0, 0.45)
        hd = (0.26, 0.44, 0.60)[((mem['stt'] - 1) // 2) % 3]
        return out(0.22, mem['spin'] * 1.40, hd)

    # ---------- change viewpoint: the ball may be hidden under the beak -----
    if st == 'relocate':
        if have and bage < 1.5 and bd < 1.7:
            go('drive')
            return out(0.24, 0.0, head_for(bd))
        k = mem['stt']
        if k <= 1:
            return out(0.0, 0.0, 0.45)
        if k <= 9:
            back = (mem['reloc_n'] % 2) == 0
            v = -0.26 if back else 0.28
            hd = 0.45 if back else (0.26, 0.44, 0.60)[((k - 2) // 3) % 3]
            return out(v, 0.0, hd)
        if k <= 11:
            return out(0.0, 0.0, 0.45)
        mem['reloc_n'] += 1
        mem['rev'] = mem['yu']
        go('search')
        return out(0.22, mem['spin'] * 1.40, 0.40)

    # =======================================================================
    # DRIVE - one continuous closed-loop run.  Far: aim at the ball.  Mid:
    # follow the line that passes the ball at the wanted sideways offset.
    # Last 0.2 m: blind (beak), hold the locked heading on odometry.
    # Commands stay sustained - stop/start pulses produced no motion at all.
    # =======================================================================
    if st == 'drive':
        if not have or bd > 1.90:
            return lose()
        if bage > 2.2 and drift > 0.16 and bd > 0.22 and not fresh:
            go('relook')
            return out(0.0, 0.0, head_for(bd))
        if bf < 0.030 or (bf < 0.16 and abs(bl) > 0.145):
            mem['cycles'] += 1
            go('backoff')
            return out(0.0, 0.0, 0.45)

        F, L, _f = plan()
        if bf <= F + mem['coast']:
            mem['sbf'] = bf
            go('settle')
            return out(0.0, 0.0, 0.60)

        hd = head_for(bd)
        if bd > 0.55:
            e = math.atan2(bl, bf)
            if abs(e) > 0.50:
                return out(0.20, 1.35 if e > 0 else -1.35, hd)
            wz = 0.0 if abs(e) < 0.07 else _c(2.0 * e, -0.90, 0.90)
            return out(0.28, wz, hd)

        if bd < 0.20:
            if mem['yawlock'] is None:
                mem['yawlock'] = yaw
            ey = _wrap(mem['yawlock'] - yaw)
            wz = 0.0 if abs(ey) < 0.08 else _c(2.5 * ey, -0.80, 0.80)
            return out(0.22, wz, 0.60)

        mem['yawlock'] = None
        s = _c(L / max(bd, 0.03), -0.95, 0.95)
        e = math.atan2(bl, bf) - math.asin(s)
        if abs(e) > 0.65:
            return out(0.20, 1.30 if e > 0 else -1.30, hd)
        if abs(e) < 0.08:
            wz = 0.0
        else:
            wz = _c(2.4 * e, -1.00, 1.00)
            if abs(wz) < 0.65:
                wz = 0.65 if wz > 0 else -0.65
        return out(0.24, wz, max(hd, 0.50) if bd < 0.42 else hd)

    # ------------- estimate went stale: stand still and look (costs nothing)
    if st == 'relook':
        if fresh:
            mem['relooks'] = 0
            go('drive')
            return out(0.24, 0.0, head_for(bd))
        k = mem['stt']
        if k <= 18:
            base = head_for(bd)
            hd = _c(base + (-0.14, 0.0, 0.16)[((k - 1) // 3) % 3], 0.08, 0.60)
            return out(0.0, 0.0, hd)
        if have and k <= 26 and abs(math.atan2(bl, bf)) > 0.25:
            e = math.atan2(bl, bf)
            return out(0.20, 1.20 if e > 0 else -1.20, head_for(bd))
        mem['relooks'] += 1
        if mem['relooks'] >= 3:
            return lose()
        go('backoff')
        return out(0.0, 0.0, 0.45)

    # ---------------------------------------- make room, then come back in
    if st == 'backoff':
        k = mem['stt']
        if k <= 1:
            return out(0.0, 0.0, 0.45)
        if k <= 9:
            return out(-0.26, 0.0, 0.45)
        if k <= 11:
            return out(0.0, 0.0, 0.50)
        mem['yawlock'] = None
        mem['sbf'] = None
        if have and bage < 2.5:
            go('drive')
            return out(0.22, 0.0, head_for(bd))
        if have:
            go('relook')
            return out(0.0, 0.0, head_for(bd))
        return lose()

    # =======================================================================
    # SETTLE - stop, grab a last look with the head down, level the head,
    # kick.  Heavily biased towards firing: every kick that was ever fired
    # connected, while hesitating cost whole episodes.
    # =======================================================================
    if st == 'settle':
        k = mem['stt']
        if k <= 3:
            return out(0.0, 0.0, 0.60)
        if k == 4 and have and mem['sbf'] is not None:
            c = _c(mem['sbf'] - bf, -0.02, 0.12)
            mem['coast'] = _c(0.6 * mem['coast'] + 0.4 * c, 0.015, 0.100)
            mem['sbf'] = None
        if not have:
            return lose()
        if spd is not None and vis and float(spd) > 0.07 and k < 25:
            return out(0.0, 0.0, 0.60)          # only a still ball counts
        if k < 7 or mem['head'] > 0.02:
            return out(0.0, 0.0, 0.0)

        foot = 'left' if bl >= -0.012 else 'right'
        lat = bl if foot == 'left' else -bl
        okf = (F_LO <= bf <= F_HI)
        okl = (lat <= LAT_MAX)
        lax = (mem['mt'] > 46.0) or (mem['cycles'] >= 3)

        if (okf and okl) or (lax and 0.020 <= bf <= 0.200 and abs(bl) <= 0.165):
            mem['foot'] = foot
            go('prekick')
            return out(0.0, 0.0, 0.0)

        mem['cycles'] += 1
        if bf > F_HI and abs(bl) <= 0.145 and mem['cycles'] < 6:
            mem['yawlock'] = None
            go('drive')
            return out(0.0, 0.0, 0.55)
        go('backoff')
        return out(0.0, 0.0, 0.45)

    # ------------------------------------- stand still, level head, fire
    if st == 'prekick':
        if mem['stt'] <= 2 or mem['head'] > 0.02:
            return out(0.0, 0.0, 0.0)
        mem['kick_t'] = t
        mem['att'] += 1
        mem['mt'] += 3.0
        mem['cycles'] = 0
        foot = mem['foot'] if mem['foot'] in ('left', 'right') else 'left'
        go('kickwait')
        return out(0.0, 0.0, 0.0, foot)

    if st == 'kickwait':
        if (t - mem['kick_t']) < 3.2:
            return out(0.0, 0.0, 0.0)
        # still running => the kick did not qualify.  Do not waste time
        # "verifying": back off, re-acquire and try the next plan.
        mem['bt'] = t - 8.0
        mem['cand'] = None
        mem['outn'] = 0
        mem['cycles'] = 0
        mem['relooks'] = 0
        mem['yawlock'] = None
        mem['sbf'] = None
        go('post')
        return out(0.0, 0.0, 0.45)

    # ------------------- back off, re-acquire (standing looks are free), retry
    if st == 'post':
        k = mem['stt']
        if k <= 2:
            return out(0.0, 0.0, 0.45)
        if k <= 11:
            return out(-0.26, 0.0, 0.45)
        if k <= 13:
            return out(0.0, 0.0, 0.50)
        if fresh or (have and bage < 1.0 and bd < 1.7):
            go('drive')
            return out(0.24, 0.0, head_for(bd))
        if k <= 34:
            hd = (0.26, 0.44, 0.60)[((k - 14) // 3) % 3]
            return out(0.0, 0.0, hd)
        return lose()

    # ------------------------------------------------------------ recovery
    if st == 'recover':
        k = mem['stt']
        if k <= 2:
            return out(0.0, 0.0, 0.40)
        if k <= 10:
            return out(-0.28, 0.0, 0.40)
        if k <= 12:
            return out(0.0, 0.0, 0.40)
        if k <= 22:
            return out(0.22, mem['spin'] * 1.40, 0.40)
        mem['cycles'] = 0
        mem['relooks'] = 0
        return lose()

    return lose()
