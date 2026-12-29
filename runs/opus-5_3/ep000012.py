import math

# ---------------------------------------------------------------- constants
# per-attempt kick-pose plan: (ball_forward target, ball_left target, foot)
# +0.055 left with the left foot satisfies both readings of the kick spec
# (offset measured from the trunk, or measured from the foot), so it is the
# default; later attempts probe around it.
PLAN = ((0.085, 0.055, 'left'),
        (0.075, 0.042, 'left'),
        (0.098, 0.072, 'left'),
        (0.085, -0.050, 'right'),
        (0.070, 0.060, 'left'),
        (0.100, 0.040, 'left'))

F_LO, F_HI = 0.048, 0.130          # acceptance window, trunk frame
L_LO, L_HI = 0.022, 0.095

MOVING = ('search', 'relocate', 'drive', 'backoff', 'nudge', 'post',
          'recover', 'relook')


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
        mem['mt'] = 0.0            # motion time spent (the real budget)
        mem['mv'] = 0              # consecutive ticks commanding motion
        mem['head'] = 0.30
        mem['spin'] = 1.0
        mem['yu'] = 0.0
        mem['yprev'] = yaw
        mem['hist'] = []
        mem['bw'] = None           # gated ball estimate, world frame
        mem['bt'] = -99.0
        mem['cand'] = None
        mem['outn'] = 0
        mem['rev'] = 0.0
        mem['att'] = 0
        mem['corr'] = 0
        mem['redo'] = 0
        mem['relooks'] = 0
        mem['coast'] = 0.035
        mem['sbf'] = None
        mem['yawlock'] = None
        mem['nudge'] = None
        mem['pre'] = None
        mem['best'] = 0.0
        mem['kick_t'] = -99.0
        mem['foot'] = 'left'

    mem['tick'] += 1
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

    # ------------------------------------------------- ball estimate (gated)
    vis = bool(obs.get('ball_visible'))
    rf = obs.get('ball_forward_m')
    rl = obs.get('ball_left_m')
    rage = obs.get('ball_age_s')
    spd = obs.get('ball_speed_mps')
    cy = math.cos(yaw)
    sy = math.sin(yaw)

    fresh = False
    if vis and rf is not None and rl is not None and (rage is None or rage <= 0.45):
        rr = math.hypot(rf, rl)
        if rf > 0.02 and 0.05 < rr < 1.70:          # reject wild projections
            wx = x + rf * cy - rl * sy
            wy = y + rf * sy + rl * cy
            if mem['bw'] is None or (t - mem['bt']) > 4.0:
                ok = True
            else:
                er = math.hypot(mem['bw'][0] - x, mem['bw'][1] - y)
                gate = 0.09 + 0.30 * er
                ok = math.hypot(wx - mem['bw'][0], wy - mem['bw'][1]) <= gate
            if not ok:
                if (mem['cand'] is not None and
                        math.hypot(wx - mem['cand'][0],
                                   wy - mem['cand'][1]) < 0.14):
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
                mem['outn'] = 0
                mem['cand'] = None
                fresh = True

    have = mem['bw'] is not None
    if have:
        dx = mem['bw'][0] - x
        dy = mem['bw'][1] - y
        bf = dx * cy + dy * sy
        bl = -dx * sy + dy * cy
        bd = math.hypot(bf, bl)
        bage = t - mem['bt']
    else:
        bf = bl = 0.0
        bd = 9.9
        bage = 99.0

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
        if have:
            mem['spin'] = 1.0 if bl >= 0.0 else -1.0
        mem['bw'] = None
        mem['bt'] = -99.0
        mem['cand'] = None
        mem['outn'] = 0
        mem['rev'] = mem['yu']
        mem['yawlock'] = None
        go('search')
        return out(0.18, mem['spin'] * 1.35, 0.35)

    def plan():
        p = PLAN[mem['att'] if mem['att'] < len(PLAN) else len(PLAN) - 1]
        return p[0], p[1], p[2]

    st = mem['st']

    # ----------------------------------------------- kick is being executed
    if obs.get('kicking'):
        if st != 'kickwait':
            mem['kick_t'] = t
            go('kickwait')
        return out(0.0, 0.0, 0.0)

    # ------------------------------------------------------ stall watchdog
    if st in MOVING and mem['mv'] >= 12:
        dp, dyw = prog(2.2)
        if dp < 0.04 and dyw < 0.22:
            mem['mv'] = 0
            if st != 'recover':
                go('recover')
                st = 'recover'

    # ------------------------------------- running out of budget: take a shot
    if (mem['mt'] > 50.0 and have and bd < 0.26 and bf > 0.01 and
            st in ('drive', 'relook', 'backoff', 'nudge', 'post', 'search')):
        mem['corr'] = 9
        mem['redo'] = 9
        mem['sbf'] = None
        go('settle')
        st = 'settle'

    # =======================================================================
    # SEARCH - a pure spin does nothing, so turn on an arc while the head
    # sweeps the band where a ball 0.3-0.9 m away projects.
    # =======================================================================
    if st == 'search':
        if have and bage < 1.5 and bd < 1.6:
            mem['foot'] = None
            mem['relooks'] = 0
            mem['corr'] = 0
            mem['yawlock'] = None
            go('drive')
            return out(0.26, 0.0, head_for(bd))
        if abs(mem['yu'] - mem['rev']) > 7.5:
            mem['rev'] = mem['yu']
            mem['spin'] = -mem['spin']
            go('relocate')
            return out(0.30, 0.0, 0.35)
        hd = (0.25, 0.45, 0.60)[((mem['stt'] - 1) // 2) % 3]
        return out(0.18, mem['spin'] * 1.35, hd)

    if st == 'relocate':
        if have and bage < 1.5 and bd < 1.6:
            mem['foot'] = None
            go('drive')
            return out(0.26, 0.0, head_for(bd))
        if mem['stt'] >= 8:
            mem['rev'] = mem['yu']
            go('search')
            return out(0.18, mem['spin'] * 1.35, 0.35)
        hd = (0.25, 0.45, 0.60)[((mem['stt'] - 1) // 2) % 3]
        return out(0.30, 0.0, hd)

    # =======================================================================
    # DRIVE - one continuous, closed-loop run at the ball.  Far away: aim at
    # the ball.  Inside 0.55 m: follow the straight line that passes the ball
    # at the wanted lateral offset.  Commands stay sustained (the gait needs
    # several ticks to get going; stop/start pulses produced no motion at all
    # in earlier versions).
    # =======================================================================
    if st == 'drive':
        if not have or bd > 1.75:
            return lose()
        if bage > 2.0 and bd > 0.26 and not fresh:
            go('relook')
            return out(0.0, 0.0, head_for(bd))
        if bf < 0.035 or (bf < 0.17 and abs(bl) > 0.135):
            go('backoff')
            return out(-0.28, 0.0, 0.45)

        F, L, foot = plan()
        if mem['foot'] is None and bd < 0.60:
            mem['foot'] = foot
        stop_bf = F + mem['coast']
        if bf <= stop_bf:
            mem['sbf'] = bf
            go('settle')
            return out(0.0, 0.0, 0.60)

        hd = head_for(bd)
        if bd > 0.55:
            e = math.atan2(bl, bf)
            if abs(e) > 0.55:
                return out(0.18, 1.4 if e > 0 else -1.4, hd)
            wz = 0.0 if abs(e) < 0.06 else _c(2.2 * e, -1.0, 1.0)
            return out(0.30, wz, hd)

        if bd < 0.185:
            # last blind stretch: hold the heading we had when still sighted
            if mem['yawlock'] is None:
                mem['yawlock'] = yaw
            ey = _wrap(mem['yawlock'] - yaw)
            wz = 0.0 if abs(ey) < 0.07 else _c(3.0 * ey, -0.9, 0.9)
            return out(0.26, wz, 0.60)

        mem['yawlock'] = None
        s = _c(L / max(bd, 0.03), -0.95, 0.95)
        e = math.atan2(bl, bf) - math.asin(s)
        if abs(e) > 0.70:
            return out(0.18, 1.4 if e > 0 else -1.4, hd)
        if abs(e) < 0.05:
            wz = 0.0
        else:
            wz = _c(2.6 * e, -1.1, 1.1)
            if abs(wz) < 0.70:
                wz = 0.70 if wz > 0 else -0.70
        return out(0.26, wz, max(hd, 0.50) if bd < 0.40 else hd)

    # --------------------------------- estimate went stale: stop and look
    if st == 'relook':
        if fresh:
            mem['relooks'] = 0
            go('drive')
            return out(0.24, 0.0, head_for(bd))
        k = mem['stt']
        if have and abs(math.atan2(bl, bf)) > 0.28 and k <= 10:
            e = math.atan2(bl, bf)
            return out(0.18, 1.3 if e > 0 else -1.3, head_for(bd))
        if k <= 20:
            return out(0.0, 0.0, (0.25, 0.42, 0.60)[((k - 1) // 3) % 3])
        mem['relooks'] += 1
        if mem['relooks'] >= 3:
            return lose()
        go('backoff')
        return out(-0.28, 0.0, 0.45)

    # ------------------------------------------ make room and come back in
    if st == 'backoff':
        if mem['stt'] <= 7:
            return out(-0.28, 0.0, 0.45)
        mem['yawlock'] = None
        mem['sbf'] = None
        if have:
            go('drive')
            return out(0.24, 0.0, head_for(bd))
        return lose()

    # =======================================================================
    # SETTLE - stop, grab the last sighting, level the head, then kick.
    # Strongly biased towards actually kicking: a bad kick costs ~6 s, never
    # kicking costs the whole episode.
    # =======================================================================
    if st == 'settle':
        k = mem['stt']
        if k <= 3:
            return out(0.0, 0.0, 0.60)
        if k == 4 and have and mem['sbf'] is not None:
            c = _c(mem['sbf'] - bf, -0.02, 0.12)
            mem['coast'] = _c(0.6 * mem['coast'] + 0.4 * c, 0.010, 0.095)
            mem['sbf'] = None
        if not have:
            return lose()
        if (spd is not None and vis and spd > 0.06 and k < 22):
            return out(0.0, 0.0, 0.0)          # only a still ball counts
        if k < 6:
            return out(0.0, 0.0, 0.0)

        F, L, foot = plan()
        sg = 1.0 if L >= 0.0 else -1.0
        lat = bl * sg
        okf = (F_LO <= bf <= F_HI)
        okl = (L_LO <= lat <= L_HI)
        lax = (mem['mt'] > 44.0) or (mem['corr'] >= 3) or (mem['redo'] >= 2)

        if (okf and okl) or (lax and 0.020 <= bf <= 0.185 and abs(bl) <= 0.14):
            mem['foot'] = foot if (okf and okl) else (
                'left' if bl >= -0.004 else 'right')
            go('prekick')
            return out(0.0, 0.0, 0.0)

        # forward distance wrong: odometry-closed short burst, then re-check
        if (not okf) and mem['corr'] < 3 and 0.0 < bf < 0.34 and abs(bl) <= 0.12:
            delta = F - bf
            dist = abs(delta) - (mem['coast'] if delta > 0 else 0.02)
            if dist < 0.012:
                dist = 0.012
            mem['corr'] += 1
            mem['nudge'] = {'x0': x, 'y0': y, 'd': dist,
                            's': 1.0 if delta > 0 else -1.0}
            go('nudge')
            return out(0.26 if delta > 0 else -0.26, 0.0, 0.0)

        # sideways offset wrong: cannot be fixed from 0.1 m, back off and redo
        if mem['redo'] < 2 and mem['mt'] < 42.0:
            mem['redo'] += 1
            mem['corr'] = 0
            mem['foot'] = None
            go('backoff')
            return out(-0.28, 0.0, 0.45)

        if 0.020 <= bf <= 0.20 and abs(bl) <= 0.16:
            mem['foot'] = 'left' if bl >= -0.004 else 'right'
            go('prekick')
            return out(0.0, 0.0, 0.0)
        mem['redo'] = 0
        mem['corr'] = 0
        mem['foot'] = None
        go('backoff')
        return out(-0.28, 0.0, 0.45)

    # ------------- short move closed on odometry (robust to a lazy gait)
    if st == 'nudge':
        p = mem['nudge']
        if p is None:
            go('settle')
            return out(0.0, 0.0, 0.0)
        moved = math.hypot(x - p['x0'], y - p['y0'])
        if moved >= p['d'] or mem['stt'] > 12:
            mem['nudge'] = None
            mem['sbf'] = None
            go('settle')
            return out(0.0, 0.0, 0.0)
        return out(0.26 * p['s'], 0.0, 0.0)

    # ---------------------------------------- stand still, level head, kick
    if st == 'prekick':
        if mem['stt'] <= 3 or mem['head'] > 0.03:
            return out(0.0, 0.0, 0.0)
        mem['pre'] = mem['bw']
        mem['kick_t'] = t
        mem['att'] += 1
        mem['mt'] += 3.0
        foot = mem['foot'] if mem['foot'] in ('left', 'right') else 'left'
        go('kickwait')
        return out(0.0, 0.0, 0.0, foot)

    if st == 'kickwait':
        if t - mem['kick_t'] < 3.2:
            return out(0.0, 0.0, 0.0)
        mem['bt'] = t - 10.0          # the ball moved: open the gate
        mem['cand'] = None
        mem['outn'] = 0
        mem['foot'] = None
        mem['corr'] = 0
        mem['redo'] = 0
        mem['relooks'] = 0
        mem['yawlock'] = None
        mem['sbf'] = None
        go('post')
        return out(0.0, 0.0, 0.42)

    # ------------------------------- back off, re-acquire, judge, try again
    if st == 'post':
        k = mem['stt']
        if k <= 7:
            return out(-0.28, 0.0, 0.42)
        if k <= 9:
            return out(0.0, 0.0, 0.45)
        if have and bage < 1.2 and mem['pre'] is not None:
            mv = math.hypot(mem['bw'][0] - mem['pre'][0],
                            mem['bw'][1] - mem['pre'][1])
            if mv > mem['best']:
                mem['best'] = mv
            if mv >= 0.34:
                go('done')
                return out(0.0, 0.0, 0.30)
            go('drive')
            return out(0.26, 0.0, head_for(bd))
        if k <= 22:
            return out(0.0, 0.0, (0.25, 0.45, 0.60)[((k - 10) // 2) % 3])
        if k <= 34:
            hd = (0.25, 0.45, 0.60)[((k - 23) // 2) % 3]
            return out(0.18, mem['spin'] * 1.3, hd)
        return lose()

    # ----------------------------------------------------------- recovery
    if st == 'recover':
        k = mem['stt']
        if k <= 7:
            return out(-0.30, 0.0, 0.40)
        if k <= 16:
            return out(0.20, mem['spin'] * 1.4, 0.40)
        mem['relooks'] = 0
        mem['corr'] = 0
        mem['redo'] = 0
        mem['foot'] = None
        return lose()

    # ------- believed success: if the episode has not ended, keep working
    if st == 'done':
        if mem['stt'] < 15:
            return out(0.0, 0.0, 0.30)
        mem['pre'] = None
        mem['corr'] = 0
        mem['redo'] = 0
        mem['foot'] = None
        return lose()

    return lose()
