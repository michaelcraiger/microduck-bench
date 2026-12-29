import math

DT = 0.2
VX = 0.30
WZ = 1.50
KL = 0.042          # target |ball_left_m| at kick (window 0.02..0.065)
STOP_F = 0.140      # stop here, then probe forward in small steps
STAGE_D = 0.36      # last range where the ball is still visible: verify here
MAXD = 1.30         # sightings beyond this are artefacts
MAXB = 0.80         # sightings outside this bearing cannot be in the camera
CAMH = 0.165
GAIN = 0.45         # actual rad/s per unit wz command (measured from traces)


def _c(v, lo, hi):
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def _wr(a):
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


def _hf(d):
    if d is None:
        return 0.42
    return _c(math.atan2(CAMH, max(d, 0.13)) + 0.05, 0.16, 0.60)


def act(obs, mem):
    try:
        return _act(obs, mem)
    except Exception:
        e = mem.get('_e', 0) + 1
        if e <= 1:
            mem.clear()
            mem['_e'] = 1
        else:
            mem['_e'] = e
        return {'vx': 0.0, 'wz': 1.2, 'head_down': 0.42, 'kick': None}


def _act(obs, mem):
    # ------------------------------------------------ raw inputs
    t = obs.get('time_s')
    if t is None:
        t = mem.get('tf', -DT) + DT
    mem['tf'] = t
    x = obs.get('x_m')
    x = 0.0 if x is None else float(x)
    y = obs.get('y_m')
    y = 0.0 if y is None else float(y)
    yaw = obs.get('yaw_rad')
    yaw = 0.0 if yaw is None else float(yaw)
    hd = obs.get('head_down')
    hd = 0.0 if hd is None else float(hd)
    kicking = bool(obs.get('kicking'))
    vis = bool(obs.get('ball_visible'))

    # ------------------------------------------------ init
    if 'st' not in mem:
        mem['st'] = 'SRCH'
        mem['t0'] = t
        mem['tact'] = t
        mem['sub'] = 0
        mem['B'] = None
        mem['nf'] = 0
        mem['tB'] = -99.0
        mem['cand'] = None
        mem['tc'] = -99.0
        mem['cy'] = 0.0
        mem['pcy'] = 0.0
        mem['pyaw'] = yaw
        mem['px'] = x
        mem['py'] = y
        mem['pt'] = t - DT
        mem['mt'] = 0.0
        mem['drift'] = 0.0
        mem['rco'] = 0.09
        mem['foot'] = 0
        mem['spin'] = 1.0
        mem['sp0'] = 0.0
        mem['sck_t'] = t
        mem['sck_y'] = 0.0
        mem['shelp'] = 0.0
        mem['lvx'] = 0.0
        mem['lwz'] = 0.0
        mem['tn_ph'] = 'go'
        mem['tn_n'] = 0
        mem['tn_r'] = 0
        mem['tn_m'] = 0.0
        mem['tn_next'] = 'STAGE'
        mem['stg'] = 0
        mem['pre'] = None
        mem['kicks'] = 0
        mem['pb'] = 0
        mem['kseen'] = False
        mem['bx'] = x
        mem['by'] = y
        mem['bw'] = 0.0

    # ------------------------------------------------ odometry
    mem['cy'] += _wr(yaw - mem['pyaw'])
    mem['pyaw'] = yaw
    cyaw = mem['cy']
    dt = max(t - mem['pt'], 1e-3)
    spd = math.hypot(x - mem['px'], y - mem['py']) / dt
    rate = (cyaw - mem['pcy']) / dt
    mem['pcy'] = cyaw
    mem['px'] = x
    mem['py'] = y
    mem['pt'] = t

    # learn the gait's natural yaw drift while walking straight
    if (not kicking) and mem['lvx'] > 0.15 and abs(mem['lwz']) < 0.18 and dt < 0.5:
        mem['drift'] = _c(0.85 * mem['drift'] + 0.15 * (rate - GAIN * mem['lwz']),
                          -0.8, 0.8)
    ff = _c(-mem['drift'] / GAIN, -0.7, 0.7)

    # ------------------------------------------------ vision -> world estimate
    if not kicking:
        rf = obs.get('ball_forward_m')
        rl = obs.get('ball_left_m')
        rage = obs.get('ball_age_s')
        if vis and rf is not None and rl is not None and (rage is None or rage <= 0.3):
            rf = float(rf)
            rl = float(rl)
            rd = math.hypot(rf, rl)
            if (0.05 < rd < MAXD and rf > 0.02 and
                    abs(math.atan2(rl, rf)) < MAXB):
                cs = math.cos(yaw)
                sn = math.sin(yaw)
                wx = x + rf * cs - rl * sn
                wy = y + rf * sn + rl * cs
                if mem['B'] is None:
                    mem['B'] = (wx, wy)
                    mem['nf'] = 1
                    mem['tB'] = t
                    mem['cand'] = None
                else:
                    ex = mem['B'][0] - x
                    ey = mem['B'][1] - y
                    pf = ex * cs + ey * sn
                    pl = -ex * sn + ey * cs
                    err = math.hypot(rf - pf, rl - pl)
                    gate = 0.12 + 0.10 * min(t - mem['tB'], 4.0)
                    if math.hypot(pf, pl) < 0.45:
                        gate = min(gate, 0.17)
                    if err <= gate:
                        a = 0.45 if mem['nf'] >= 2 else 0.75
                        mem['B'] = (mem['B'][0] + a * (wx - mem['B'][0]),
                                    mem['B'][1] + a * (wy - mem['B'][1]))
                        mem['nf'] = min(mem['nf'] + 1, 9)
                        mem['tB'] = t
                        mem['cand'] = None
                    else:
                        c = mem['cand']
                        if (c is not None and (t - mem['tc']) < 2.0 and
                                math.hypot(wx - c[0], wy - c[1]) < 0.17):
                            mem['B'] = (wx, wy)
                            mem['nf'] = 2
                            mem['tB'] = t
                            mem['cand'] = None
                        else:
                            mem['cand'] = (wx, wy)
                            mem['tc'] = t

    if mem['B'] is not None:
        cs = math.cos(yaw)
        sn = math.sin(yaw)
        ex = mem['B'][0] - x
        ey = mem['B'][1] - y
        bf = ex * cs + ey * sn
        bl = -ex * sn + ey * cs
        bd = math.hypot(bf, bl)
    else:
        bf = bl = bd = None

    # ------------------------------------------------ helpers
    def out(vx, wz, head, kick=None):
        vx = _c(vx, -0.3, 0.3)
        wz = _c(wz, -1.5, 1.5)
        if mem['lvx'] > 0.12 and vx < -0.05:
            vx = 0.0                      # never reverse instantly
        if abs(vx) > 0.02 or abs(wz) > 0.06:
            mem['mt'] += DT
        mem['lvx'] = vx
        mem['lwz'] = wz
        return {'vx': vx, 'wz': wz, 'head_down': _c(head, 0.0, 0.6), 'kick': kick}

    def go(s):
        mem['st'] = s
        mem['t0'] = t
        mem['tact'] = t
        mem['sub'] = 0
        if s == 'SRCH':
            mem['sp0'] = cyaw
            mem['sck_t'] = t
            mem['sck_y'] = cyaw
        elif s == 'TURN':
            mem['tn_ph'] = 'go'
            mem['tn_r'] = 0

    def route():
        mem['foot'] = 0
        if mem['B'] is None:
            go('SRCH')
        elif bd > STAGE_D + 0.05:
            go('APPR')
        else:
            mem['stg'] = 0
            go('STAGE')

    def berr_of(s):
        if bf is None:
            return 0.0
        tb = math.atan2(s * KL, max(bf, 0.05))
        return _wr(math.atan2(bl, bf) - tb)

    # ------------------------------------------------ kick in progress
    if kicking:
        mem['kseen'] = True
        mem['mt'] += min(dt, 3.2)
        mem['lvx'] = 0.0
        mem['lwz'] = 0.0
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    st = mem['st']
    el = t - mem['t0']

    # ------------------------------------------------ watchdog
    if st != 'DONE' and (t - mem['tact']) > 30.0:
        mem['B'] = None
        mem['nf'] = 0
        mem['cand'] = None
        mem['foot'] = 0
        mem['spin'] = -mem['spin']
        go('SRCH')
        return out(0.0, 0.0, 0.42)

    # ------------------------------------------------ last-chance shot
    if (t > 102.0 and mem['kicks'] == 0 and bf is not None and
            0.02 < bf < 0.30 and abs(bl) < 0.14 and
            st not in ('SET', 'KICK', 'EVAL', 'PROBE', 'DONE')):
        mem['foot'] = 1 if bl >= 0.0 else -1
        go('SET')
        return out(0.0, 0.0, 0.0)

    # ================================================ SEARCH (spin in place)
    if st == 'SRCH':
        if mem['B'] is not None and mem['nf'] >= 2 and (t - mem['tB']) < 1.0:
            route()
            return out(0.0, 0.0, _hf(bd))
        if el < 0.8:
            return out(0.0, 0.0, 0.42)
        head = 0.33 if int((el - 0.8) / 1.0) % 2 == 0 else 0.48
        if (t - mem['sck_t']) > 3.0:
            if abs(cyaw - mem['sck_y']) < 0.45:
                if mem['shelp'] == 0.0:
                    mem['shelp'] = 0.15
                else:
                    mem['shelp'] = 0.0
                    mem['spin'] = -mem['spin']
            else:
                mem['shelp'] = 0.0
            mem['sck_t'] = t
            mem['sck_y'] = cyaw
            mem['tact'] = t
        if abs(cyaw - mem['sp0']) > 7.6:
            go('RELOC')
            return out(VX, 0.0, 0.42)
        return out(mem['shelp'], WZ * mem['spin'], head)

    # ================================================ RELOCATE
    if st == 'RELOC':
        if mem['B'] is not None and mem['nf'] >= 2 and (t - mem['tB']) < 1.0:
            route()
            return out(0.0, 0.0, _hf(bd))
        if mem['sub'] == 0:
            mem['bx'] = x
            mem['by'] = y
            mem['sub'] = 1
        moved = math.hypot(x - mem['bx'], y - mem['by'])
        if moved < 0.45 and el < 5.5:
            head = 0.33 if int(el / 1.0) % 2 == 0 else 0.48
            return out(VX, _c(ff, -0.5, 0.5), head)
        mem['spin'] = -mem['spin']
        go('SRCH')
        return out(0.0, 0.0, 0.42)

    # ================================================ LOOK (stand, reacquire)
    if st == 'LOOK':
        base = _hf(bd if bd is not None else 0.45)
        if (mem['B'] is not None and mem['nf'] >= 2 and
                (t - mem['tB']) < 0.6 and el > 0.4):
            route()
            return out(0.0, 0.0, base)
        if el > 3.4:
            if (mem['B'] is not None and (t - mem['tB']) < 10.0 and
                    bd is not None and bd < 0.65):
                route()
                return out(0.0, 0.0, base)
            mem['B'] = None
            mem['nf'] = 0
            mem['cand'] = None
            go('SRCH')
            return out(0.0, 0.0, 0.42)
        dd = (0.0, 0.0, 0.08, 0.08, -0.08, -0.08)[int(el / DT) % 6]
        return out(0.0, 0.0, base + dd)

    # ================================================ APPROACH (continuous)
    if st == 'APPR':
        if mem['B'] is None:
            go('SRCH')
            return out(0.0, 0.0, 0.42)
        if bd > 1.5:
            mem['B'] = None
            mem['nf'] = 0
            go('SRCH')
            return out(0.0, 0.0, 0.42)
        if bd <= STAGE_D:
            mem['stg'] = 0
            go('STAGE')
            return out(0.0, 0.0, _hf(bd))
        if (t - mem['tB']) > 5.0 or el > 26.0:
            go('LOOK')
            return out(0.0, 0.0, _hf(bd))
        head = _hf(bd)
        be = math.atan2(bl, bf) if bf > 0.05 else math.atan2(bl, 0.05)
        if mem['sub'] == 1:                       # in-place turn, hysteresis
            if abs(be) < 0.10:
                mem['sub'] = 0
            else:
                m = WZ if abs(be) > 0.30 else 0.85
                return out(0.0, m * (1.0 if be > 0 else -1.0), head)
        if abs(be) > 0.33:
            mem['sub'] = 1
            return out(0.0, WZ * (1.0 if be > 0 else -1.0), head)
        return out(VX, _c(2.0 * be + 0.8 * ff, -0.85, 0.85), head)

    # ================================================ STAGE (stop & verify)
    if st == 'STAGE':
        if mem['B'] is None:
            go('SRCH')
            return out(0.0, 0.0, 0.42)
        head = _hf(bd)
        fresh = (mem['nf'] >= 2 and (t - mem['tB']) < 0.5)
        if el < 0.8 or (not fresh and el < 2.6):
            dd = (0.0, 0.0, 0.06, 0.06, -0.06, -0.06)[int(el / DT) % 6]
            return out(0.0, 0.0, head + dd)
        if not fresh and (t - mem['tB']) > 9.0:
            mem['B'] = None
            mem['nf'] = 0
            go('SRCH')
            return out(0.0, 0.0, 0.42)
        if bd > 0.52:
            mem['foot'] = 0
            go('APPR')
            return out(0.0, 0.0, head)
        if bf < 0.06:
            go('BACK')
            return out(0.0, 0.0, 0.42)
        if mem['foot'] == 0:
            mem['foot'] = 1 if bl >= -0.005 else -1
        be = berr_of(mem['foot'])
        if abs(be) > 0.11 and mem['stg'] < 4:
            mem['stg'] += 1
            mem['tn_next'] = 'STAGE'
            go('TURN')
            return out(0.0, 0.0, head)
        mem['stg'] = 0
        go('FINAL')
        return out(0.0, 0.0, head)

    # ================================================ TURN (closed loop)
    if st == 'TURN':
        if mem['B'] is None:
            go('SRCH')
            return out(0.0, 0.0, 0.42)
        s = mem['foot'] if mem['foot'] != 0 else (1 if bl >= 0 else -1)
        be = berr_of(s)
        head = _hf(bd)
        if mem['tn_ph'] == 'go':
            if abs(be) <= mem['rco'] or el > 6.0:
                mem['tn_ph'] = 'rest'
                mem['tn_n'] = 3
                mem['tn_m'] = cyaw
                return out(0.0, 0.0, head)
            a = abs(be)
            m = WZ if a > 0.30 else (0.9 if a > 0.15 else 0.65)
            return out(0.0, m * (1.0 if be > 0 else -1.0), head)
        mem['tn_n'] -= 1
        if mem['tn_n'] > 0:
            return out(0.0, 0.0, head)
        mem['rco'] = _c(0.6 * mem['rco'] + 0.4 * abs(cyaw - mem['tn_m']), 0.03, 0.22)
        mem['tn_r'] += 1
        if abs(be) <= 0.11 or mem['tn_r'] >= 3:
            go(mem['tn_next'])
            return out(0.0, 0.0, head)
        mem['tn_ph'] = 'go'
        mem['tact'] = t
        return out(0.0, 0.0, head)

    # ================================================ FINAL (steered run-in)
    if st == 'FINAL':
        if mem['B'] is None:
            go('SRCH')
            return out(0.0, 0.0, 0.42)
        if bd > 0.55:
            mem['foot'] = 0
            go('APPR')
            return out(0.0, 0.0, _hf(bd))
        s = mem['foot'] if mem['foot'] != 0 else 1
        if bf <= STOP_F or el > 9.0:
            go('SET')
            return out(0.0, 0.0, 0.0)
        be = berr_of(s)
        if abs(be) > 0.65:
            go('BACK')
            return out(0.0, 0.0, 0.42)
        head = _hf(bd) if bf > 0.25 else 0.0
        return out(VX, _c(2.4 * be + 0.6 * ff, -0.85, 0.85), head)

    # ================================================ SETTLE then KICK
    if st == 'SET':
        bs = obs.get('ball_speed_mps')
        if vis and bs is not None and bs > 0.10 and el < 2.5:
            return out(0.0, 0.0, 0.0)
        if (el >= 1.0 and hd <= 0.06 and spd < 0.03) or el > 3.5:
            s = mem['foot'] if mem['foot'] != 0 else 1
            mem['foot'] = s
            mem['pre'] = mem['B']
            mem['kicks'] += 1
            mem['kseen'] = False
            mem['mt'] += 3.0
            go('KICK')
            mem['lvx'] = 0.0
            mem['lwz'] = 0.0
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0,
                    'kick': 'left' if s > 0 else 'right'}
        return out(0.0, 0.0, 0.0)

    # ================================================ KICK
    if st == 'KICK':
        s = mem['foot'] if mem['foot'] != 0 else 1
        if mem['kseen'] or el > 2.6:
            mem['kseen'] = False
            mem['nf'] = 1                      # demand re-confirmation
            go('EVAL')
            return out(0.0, 0.0, 0.40)
        if el < 0.6:
            mem['lvx'] = 0.0
            mem['lwz'] = 0.0
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0,
                    'kick': 'left' if s > 0 else 'right'}
        return out(0.0, 0.0, 0.0)

    # ================================================ EVALUATE
    if st == 'EVAL':
        head = (0.40, 0.52, 0.58)[int(el / 0.9) % 3]
        wait = 2.2 if mem['pb'] > 0 else 2.9
        if mem['B'] is not None and (t - mem['tB']) < 0.8:
            pre = mem['pre']
            if pre is not None and mem['nf'] >= 3:
                disp = math.hypot(mem['B'][0] - pre[0], mem['B'][1] - pre[1])
                if disp >= 0.40:
                    go('DONE')
                    return out(0.0, 0.0, 0.32)
            if mem['nf'] >= 2:
                mem['pb'] = 0
                route()
                return out(0.0, 0.0, head)
        if el < wait:
            return out(0.0, 0.0, head)
        if mem['mt'] > 52.0 or t > 110.0:
            go('DONE')
            return out(0.0, 0.0, 0.32)
        go('PROBE')                       # unseen => probably still at our feet
        return out(0.0, 0.0, 0.0)

    # ================================================ PROBE (creep & re-kick)
    if st == 'PROBE':
        if (mem['pb'] >= 3 or mem['B'] is None or bf is None or bf < 0.015 or
                mem['mt'] > 50.0):
            go('BACK')
            return out(0.0, 0.0, 0.42)
        if mem['sub'] == 0:
            mem['bx'] = x
            mem['by'] = y
            mem['sub'] = 1
        moved = math.hypot(x - mem['bx'], y - mem['by'])
        if moved < 0.033 and el < 1.4:
            s = mem['foot'] if mem['foot'] != 0 else 1
            return out(VX, _c(1.5 * berr_of(s) + 0.6 * ff, -0.5, 0.5), 0.0)
        mem['pb'] += 1
        go('SET')
        return out(0.0, 0.0, 0.0)

    # ================================================ BACK OFF
    if st == 'BACK':
        mem['foot'] = 0
        mem['pb'] = 0
        mem['stg'] = 0
        if mem['sub'] == 0:
            mem['bx'] = x
            mem['by'] = y
            mem['sub'] = 1
        moved = math.hypot(x - mem['bx'], y - mem['by'])
        if mem['sub'] == 1:
            if moved > 0.26:
                go('LOOK')
                return out(0.0, 0.0, 0.45)
            if el < 2.6:
                return out(-VX, 0.0, 0.45)
            if moved > 0.08:
                go('LOOK')
                return out(0.0, 0.0, 0.45)
            mem['sub'] = 2
            mem['t0'] = t
            mem['bw'] = cyaw
            return out(0.0, WZ, 0.45)
        if mem['sub'] == 2:
            if abs(cyaw - mem['bw']) < 2.9 and el < 9.0:
                return out(0.0, WZ, 0.45)
            mem['sub'] = 3
            mem['t0'] = t
            mem['bx'] = x
            mem['by'] = y
            return out(VX, 0.0, 0.45)
        if mem['sub'] == 3:
            if moved < 0.33 and el < 5.0:
                return out(VX, _c(ff, -0.5, 0.5), 0.45)
            mem['sub'] = 4
            mem['t0'] = t
            mem['bw'] = cyaw
            return out(0.0, WZ, 0.45)
        if abs(cyaw - mem['bw']) < 2.9 and el < 9.0:
            return out(0.0, WZ, 0.45)
        go('LOOK')
        return out(0.0, 0.0, 0.45)

    # ================================================ DONE
    if st == 'DONE':
        return out(0.0, 0.0, 0.32)

    go('SRCH')
    return out(0.0, 0.0, 0.42)
