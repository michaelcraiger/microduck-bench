import math

DT = 0.2
VX = 0.30
WZ = 1.50
KF = 0.085          # target ball_forward_m at kick   (window 0.06..0.10)
KL = 0.043          # target |ball_left_m| at kick     (window 0.02..0.065)
CAM_H = 0.17
LOCK_D = 0.19       # last checkpoint where the ball is still visible
FAR_OK = 1.25       # sightings farther than this are artefacts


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
    """Head tilt that puts a ball at distance d above the beak."""
    if d is None:
        return 0.40
    return _c(math.atan2(CAM_H, max(d, 0.12)) + 0.10, 0.15, 0.60)


def act(obs, mem):
    try:
        return _act(obs, mem)
    except Exception:
        n = mem.get('_e', 0) + 1
        if n <= 1:
            mem.clear()
            mem['_e'] = 1
        else:
            mem['_e'] = n
        return {'vx': 0.0, 'wz': 1.2, 'head_down': 0.40, 'kick': None}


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
        mem['tch'] = t
        mem['sub'] = 0
        mem['B'] = None
        mem['nf'] = 0
        mem['tB'] = -99.0
        mem['cand'] = None
        mem['tc'] = -99.0
        mem['cy'] = 0.0
        mem['pyaw'] = yaw
        mem['px'] = x
        mem['py'] = y
        mem['pt'] = t - DT
        mem['mt'] = 0.0
        mem['foot'] = 0
        mem['spin'] = 1.0
        mem['mpp'] = 0.035          # metres per commanded forward step
        mem['rpp'] = 0.13           # radians per commanded turn step
        mem['fco'] = 0.035          # forward coast after the last command
        mem['rco'] = 0.08           # turn coast
        mem['bu'] = None
        mem['cl'] = 'see'
        mem['ncl'] = 0
        mem['hcl'] = 0.40
        mem['fin'] = False
        mem['kicks'] = 0
        mem['pre'] = None
        mem['tk'] = -99.0
        mem['kseen'] = False
        mem['sc'] = 0
        mem['sph'] = 'look'
        mem['sn'] = 5
        mem['stuck'] = 0
        mem['bx'] = x
        mem['by'] = y

    # ------------------------------------------------ odometry
    mem['cy'] += _wr(yaw - mem['pyaw'])
    mem['pyaw'] = yaw
    cyaw = mem['cy']
    dt = max(t - mem['pt'], 1e-3)
    spd = math.hypot(x - mem['px'], y - mem['py']) / dt
    mem['px'] = x
    mem['py'] = y
    mem['pt'] = t

    # ------------------------------------------------ vision -> world estimate
    if not kicking:
        rf = obs.get('ball_forward_m')
        rl = obs.get('ball_left_m')
        rage = obs.get('ball_age_s')
        if vis and rf is not None and rl is not None and (rage is None or rage <= 0.3):
            rf = float(rf)
            rl = float(rl)
            rd = math.hypot(rf, rl)
            if 0.05 < rd < FAR_OK:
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
                    ddx = mem['B'][0] - x
                    ddy = mem['B'][1] - y
                    pf = ddx * cs + ddy * sn
                    pl = -ddx * sn + ddy * cs
                    pd = math.hypot(pf, pl)
                    e = math.hypot(rf - pf, rl - pl)
                    gate = 0.11 + 0.13 * min(t - mem['tB'], 4.0)
                    if pd < 0.38:
                        gate = min(gate, 0.15)
                    if e <= gate:
                        a = 0.5 if mem['nf'] > 1 else 0.8
                        mem['B'] = (mem['B'][0] + a * (wx - mem['B'][0]),
                                    mem['B'][1] + a * (wy - mem['B'][1]))
                        mem['nf'] = min(mem['nf'] + 1, 8)
                        mem['tB'] = t
                        mem['cand'] = None
                    else:
                        c = mem['cand']
                        if (c is not None and (t - mem['tc']) < 2.5 and
                                math.hypot(wx - c[0], wy - c[1]) < 0.18):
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
        ddx = mem['B'][0] - x
        ddy = mem['B'][1] - y
        bf = ddx * cs + ddy * sn
        bl = -ddx * sn + ddy * cs
        bd = math.hypot(bf, bl)
    else:
        bf = bl = bd = None

    # ------------------------------------------------ helpers
    def out(vx, wz, head, kick=None):
        vx = _c(vx, -0.3, 0.3)
        wz = _c(wz, -1.5, 1.5)
        if abs(vx) > 0.02 or abs(wz) > 0.05:
            mem['mt'] += DT
            mem['tch'] = t
        return {'vx': vx, 'wz': wz, 'head_down': _c(head, 0.0, 0.6), 'kick': kick}

    def goto(s):
        mem['st'] = s
        mem['t0'] = t
        mem['tch'] = t
        mem['sub'] = 0
        mem['bu'] = None
        mem['fin'] = False

    def route():
        if mem['B'] is None:
            mem['sc'] = 0
            goto('SRCH')
        elif bd > 0.40:
            goto('APPR')
        else:
            mem['cl'] = 'see'
            mem['ncl'] = 0
            goto('CLOSE')

    def bprog(b):
        if b['k'] == 'F':
            return ((x - b['x0']) * math.cos(b['h0']) +
                    (y - b['y0']) * math.sin(b['h0'])) * b['dir']
        return (cyaw - b['w0']) * b['dir']

    def bstart(kind, need, maxn=None, steer=0.0, ft=-9.0):
        a = abs(need)
        per = mem['mpp'] if kind == 'F' else mem['rpp']
        if maxn is None:
            maxn = int(a / max(per, 1e-3) * 1.7) + 3
        mem['bu'] = {'k': kind, 'need': a, 'dir': 1.0 if need >= 0 else -1.0,
                     'n': 0, 'maxn': int(_c(maxn, 1, 30)), 'ph': 'run',
                     'rest': 0, 'x0': x, 'y0': y, 'h0': yaw, 'w0': cyaw,
                     'sv': 0.0, 'str': steer, 'ft': ft}

    def bstop(b):
        if b['ph'] == 'run':
            b['ph'] = 'rest'
            b['rest'] = 4
            b['sv'] = bprog(b)

    def bstep(head):
        """Run the active burst.  Returns an action, or None when finished."""
        b = mem['bu']
        if b is None:
            return None
        p = bprog(b)
        if b['ph'] == 'run':
            co = mem['fco'] if b['k'] == 'F' else mem['rco']
            if p >= b['need'] - co or b['n'] >= b['maxn']:
                b['ph'] = 'rest'
                b['rest'] = 4
                b['sv'] = p
                return out(0.0, 0.0, head)
            b['n'] += 1
            if b['k'] == 'F':
                st = b['str'] if b['dir'] > 0 else 0.0
                return out(VX * b['dir'], st, head)
            return out(0.0, WZ * b['dir'], head)
        if b['ph'] == 'rest':
            b['rest'] -= 1
            if b['rest'] > 0:
                return out(0.0, 0.0, head)
            n = max(1, b['n'])
            if b['k'] == 'F':
                if p > 0.010:
                    mem['mpp'] = _c(0.6 * mem['mpp'] + 0.4 * (p / n), 0.008, 0.09)
                    mem['stuck'] = 0
                elif b['n'] >= 3:
                    mem['stuck'] += 1
                mem['fco'] = _c(0.6 * mem['fco'] + 0.4 * max(p - b['sv'], 0.0),
                                0.0, 0.07)
            else:
                if p > 0.06:
                    mem['rpp'] = _c(0.6 * mem['rpp'] + 0.4 * (p / n), 0.03, 0.40)
                mem['rco'] = _c(0.6 * mem['rco'] + 0.4 * max(p - b['sv'], 0.0),
                                0.0, 0.25)
            mem['bu'] = None
            return None
        mem['bu'] = None
        return None

    # ------------------------------------------------ kick in progress
    if kicking:
        mem['kseen'] = True
        mem['mt'] += min(dt, 3.2)
        mem['tch'] = t
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    desp = (mem['mt'] > 44.0) or (t > 96.0)
    if desp:
        flo, fhi, llo, lhi = 0.042, 0.120, 0.012, 0.076
    else:
        flo, fhi, llo, lhi = 0.055, 0.105, 0.021, 0.064

    st = mem['st']

    # ------------------------------------------------ deadlock watchdog
    if (t - mem['tch']) > 24.0 and st not in ('DONE',):
        mem['B'] = None
        mem['nf'] = 0
        mem['cand'] = None
        mem['foot'] = 0
        mem['spin'] = -mem['spin']
        mem['sc'] = 0
        goto('SRCH')
        return out(0.0, 0.0, 0.42)

    # ------------------------------------------------ end-of-run desperation
    if (t > 106.0 and st not in ('SET', 'KICK', 'EVAL', 'DONE') and
            bf is not None and 0.02 < bf < 0.22 and abs(bl) < 0.12):
        mem['foot'] = 1 if bl >= 0.0 else -1
        goto('SET')
        return out(0.0, 0.0, 0.0)

    # ================================================ SEARCH
    if st == 'SRCH':
        if mem['B'] is not None and mem['nf'] >= 2 and (t - mem['tB']) < 1.5:
            mem['foot'] = 0
            route()
            return out(0.0, 0.0, _hf(bd))
        if mem['sc'] < 9:
            head = 0.42
        else:
            head = 0.30 if (mem['sc'] % 2 == 0) else 0.56
        if mem['sph'] == 'look':
            if mem['sn'] > 0:
                mem['sn'] -= 1
                return out(0.0, 0.0, head)
            mem['sc'] += 1
            if mem['sc'] >= 17:
                mem['sc'] = 0
                goto('RELOC')
                return out(0.0, 0.0, 0.42)
            mem['sph'] = 'turn'
            mem['sn'] = int(_c(round(0.42 / max(mem['rpp'], 0.04)), 2, 8))
            if mem['sc'] < 9:
                head = 0.42
            else:
                head = 0.30 if (mem['sc'] % 2 == 0) else 0.56
            return out(0.0, WZ * mem['spin'], head)
        if mem['sn'] > 0:
            mem['sn'] -= 1
            return out(0.0, WZ * mem['spin'], head)
        mem['sph'] = 'look'
        mem['sn'] = 4
        return out(0.0, 0.0, head)

    # ================================================ RELOCATE
    if st == 'RELOC':
        if mem['B'] is not None and mem['nf'] >= 2 and (t - mem['tB']) < 1.2:
            mem['foot'] = 0
            route()
            return out(0.0, 0.0, _hf(bd))
        if mem['bu'] is None and mem['sub'] == 0:
            mem['sub'] = 1
            bstart('F', 0.45)
        a = bstep(0.42)
        if a is not None:
            return a
        mem['spin'] = -mem['spin']
        mem['sc'] = 0
        mem['sph'] = 'look'
        mem['sn'] = 4
        goto('SRCH')
        return out(0.0, 0.0, 0.42)

    # ================================================ LOOK (stand & find)
    if st == 'LOOK':
        el = t - mem['t0']
        base = _hf(bd if bd is not None else 0.42)
        if (mem['B'] is not None and mem['nf'] >= 2 and
                (t - mem['tB']) < 0.5 and el > 0.5):
            route()
            return out(0.0, 0.0, base)
        if el > 2.8:
            if (mem['B'] is not None and (t - mem['tB']) < 10.0 and
                    bd is not None and bd < 0.33):
                mem['cl'] = 'see'
                mem['ncl'] = 0
                goto('CLOSE')
                return out(0.0, 0.0, base)
            mem['B'] = None
            mem['nf'] = 0
            mem['cand'] = None
            mem['sc'] = 0
            mem['sph'] = 'look'
            mem['sn'] = 4
            goto('SRCH')
            return out(0.0, 0.0, 0.42)
        sweep = (0.0, 0.0, 0.12, 0.12, -0.10, -0.10)
        return out(0.0, 0.0, base + sweep[int(el / DT) % 6])

    # ================================================ APPROACH (far)
    if st == 'APPR':
        if mem['B'] is None:
            mem['sc'] = 0
            goto('SRCH')
            return out(0.0, 0.0, 0.42)
        head = _hf(bd)
        if mem['bu'] is not None:
            b = mem['bu']
            if b['k'] == 'F' and b['dir'] > 0 and bd < 0.27:
                bstop(b)
            a = bstep(head)
            if a is not None:
                return a
        if bd <= 0.34:
            mem['foot'] = 0
            mem['cl'] = 'see'
            mem['ncl'] = 0
            goto('CLOSE')
            return out(0.0, 0.0, head)
        if (t - mem['tB']) > 4.5:
            goto('LOOK')
            return out(0.0, 0.0, head)
        if (t - mem['t0']) > 32.0 or mem['stuck'] >= 3:
            mem['stuck'] = 0
            mem['B'] = None
            mem['nf'] = 0
            mem['sc'] = 0
            goto('SRCH')
            return out(0.0, 0.0, 0.42)
        bear = math.atan2(bl, max(bf, 0.05))
        if abs(bear) > 0.17 and abs(bear) > 0.8 * mem['rpp']:
            bstart('T', bear, maxn=14)
        else:
            need = min(bd - 0.26, 0.40)
            if need < 0.04:
                mem['foot'] = 0
                mem['cl'] = 'see'
                mem['ncl'] = 0
                goto('CLOSE')
                return out(0.0, 0.0, head)
            bstart('F', need, steer=_c(1.2 * bear, -0.5, 0.5))
        a = bstep(head)
        return a if a is not None else out(0.0, 0.0, head)

    # ================================================ CLOSE (fine placement)
    if st == 'CLOSE':
        if mem['B'] is None:
            mem['sc'] = 0
            goto('SRCH')
            return out(0.0, 0.0, 0.42)
        if mem['bu'] is not None:
            b = mem['bu']
            if b['k'] == 'F' and b['dir'] > 0 and bf is not None and bf <= b['ft']:
                bstop(b)
            a = bstep(mem['hcl'])
            if a is not None:
                return a
            if mem['fin']:
                mem['fin'] = False
                goto('SET')
                return out(0.0, 0.0, 0.0)
            mem['cl'] = 'see'
            mem['t0'] = t
        if bd > 0.46:
            mem['foot'] = 0
            goto('APPR')
            return out(0.0, 0.0, _hf(bd))
        el = t - mem['t0']
        if mem['cl'] == 'see':
            seehead = _hf(max(bd, 0.15))
            if bf < 0.155:
                mem['cl'] = 'dec'
            else:
                fresh = (mem['nf'] >= 2 and (t - mem['tB']) < 0.5)
                if (fresh and el > 0.4) or el > 2.4:
                    mem['cl'] = 'dec'
                else:
                    sweep = (0.0, 0.0, 0.05, 0.05, -0.05, -0.05)
                    return out(0.0, 0.0, seehead + sweep[int(el / DT) % 6])

        # ---- decide ----
        mem['ncl'] += 1
        s = mem['foot']
        if s == 0:
            s = 1 if bl >= -0.004 else -1
            mem['foot'] = s
        lat = bl * s

        if (t - mem['tB']) > 15.0 and bf > 0.13:
            mem['foot'] = 0
            goto('BACK')
            return out(0.0, 0.0, 0.42)
        if bf < 0.025 or (bf < 0.05 and abs(bl) > 0.11):
            mem['foot'] = 0
            goto('BACK')
            return out(0.0, 0.0, 0.42)
        if flo <= bf <= fhi and llo <= lat <= lhi:
            goto('SET')
            return out(0.0, 0.0, 0.0)
        if mem['ncl'] > 18 or (t - mem['t0']) > 28.0:
            if bf < 0.16 and lat > -0.01:
                goto('SET')
                return out(0.0, 0.0, 0.0)
            mem['foot'] = 0
            goto('BACK')
            return out(0.0, 0.0, 0.42)

        laterr = bl - s * KL
        th = math.atan2(laterr, max(bf, 0.05))
        tolat = max(0.020, 0.085 * bf)
        if abs(laterr) > tolat and abs(th) > 0.75 * mem['rpp'] and bf > 0.095:
            mem['hcl'] = _hf(max(bd, 0.15))
            bstart('T', th, maxn=9)
            a = bstep(mem['hcl'])
            return a if a is not None else out(0.0, 0.0, mem['hcl'])

        if bf > LOCK_D + 0.045:
            tgt = max(LOCK_D, 0.55 * bf)
            mem['hcl'] = _hf(max(tgt, 0.15))
            bstart('F', bf - tgt, steer=_c(1.2 * th, -0.45, 0.45), ft=tgt)
        else:
            need = bf - KF
            if need < max(0.020, 0.55 * mem['mpp']):
                goto('SET')
                return out(0.0, 0.0, 0.0)
            mem['hcl'] = 0.0
            mem['fin'] = True
            bstart('F', need, ft=KF - 0.005)
        a = bstep(mem['hcl'])
        return a if a is not None else out(0.0, 0.0, mem['hcl'])

    # ================================================ BACK OFF
    if st == 'BACK':
        head = 0.42
        mem['foot'] = 0
        mem['ncl'] = 0
        if mem['bu'] is not None:
            a = bstep(head)
            if a is not None:
                return a
        stg = mem['sub']
        if stg == 0:
            mem['bx'] = x
            mem['by'] = y
            mem['sub'] = 1
            bstart('F', -0.22, maxn=9)
            a = bstep(head)
            return a if a is not None else out(0.0, 0.0, head)
        if stg == 1:
            if math.hypot(x - mem['bx'], y - mem['by']) > 0.11:
                goto('LOOK')
                return out(0.0, 0.0, head)
            mem['sub'] = 2
            bstart('T', math.pi * mem['spin'], maxn=24)
            a = bstep(head)
            return a if a is not None else out(0.0, 0.0, head)
        if stg == 2:
            mem['sub'] = 3
            bstart('F', 0.34)
            a = bstep(head)
            return a if a is not None else out(0.0, 0.0, head)
        if stg == 3:
            mem['sub'] = 4
            bstart('T', math.pi * mem['spin'], maxn=24)
            a = bstep(head)
            return a if a is not None else out(0.0, 0.0, head)
        goto('LOOK')
        return out(0.0, 0.0, head)

    # ================================================ SETTLE, THEN KICK
    if st == 'SET':
        el = t - mem['t0']
        bs = obs.get('ball_speed_mps')
        if vis and bs is not None and bs > 0.12 and el < 2.2:
            return out(0.0, 0.0, 0.0)
        if (el >= 1.0 and hd <= 0.06 and spd < 0.035) or el > 3.2:
            s = mem['foot'] if mem['foot'] != 0 else 1
            mem['foot'] = s
            mem['pre'] = mem['B']
            mem['tk'] = t
            mem['kicks'] += 1
            mem['kseen'] = False
            goto('KICK')
            mem['tk'] = t
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0,
                    'kick': 'left' if s > 0 else 'right'}
        return out(0.0, 0.0, 0.0)

    # ================================================ KICK
    if st == 'KICK':
        s = mem['foot'] if mem['foot'] != 0 else 1
        if mem['kseen'] or (t - mem['tk']) > 2.6:
            mem['kseen'] = False
            mem['B'] = None
            mem['nf'] = 0
            mem['cand'] = None
            mem['foot'] = 0
            goto('EVAL')
            return out(0.0, 0.0, 0.36)
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0,
                'kick': 'left' if s > 0 else 'right'}

    # ================================================ EVALUATE THE KICK
    if st == 'EVAL':
        el = t - mem['t0']
        base = 0.30 if int(el / 0.9) % 2 == 0 else 0.52
        if mem['B'] is not None and mem['nf'] >= 2 and (t - mem['tB']) < 0.8:
            pre = mem['pre']
            if pre is not None:
                disp = math.hypot(mem['B'][0] - pre[0], mem['B'][1] - pre[1])
                if disp >= 0.36:
                    goto('DONE')
                    return out(0.0, 0.0, 0.30)
            mem['foot'] = 0
            mem['ncl'] = 0
            route()
            return out(0.0, 0.0, base)
        if el < 3.4:
            return out(0.0, 0.0, base)
        mem['foot'] = 0
        mem['sc'] = 0
        mem['sph'] = 'look'
        mem['sn'] = 4
        goto('SRCH')
        return out(0.0, 0.0, 0.42)

    # ================================================ DONE
    if st == 'DONE':
        return out(0.0, 0.0, 0.30)

    mem['sc'] = 0
    goto('SRCH')
    return out(0.0, 0.0, 0.42)
