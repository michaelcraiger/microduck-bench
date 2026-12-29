import math

DT = 0.2
VX = 0.30
WZ = 1.50
KF = 0.080          # target ball_forward_m at kick  (window 0.06..0.10)
KL = 0.042          # target |ball_left_m| at kick   (window 0.02..0.065)
CAM_H = 0.17
MAXD = 1.20         # sightings farther than this are spurious


def _c(v, lo, hi):
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def _w(a):
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


def _head_for(d):
    if d is None:
        return 0.42
    return _c(math.atan2(CAM_H, max(d, 0.11)) + 0.10, 0.18, 0.60)


def act(obs, mem):
    try:
        return _act(obs, mem)
    except Exception:
        n = mem.get('_err', 0) + 1
        if n == 1:
            mem.clear()
            mem['_err'] = 1
        else:
            mem['_err'] = n
        return {'vx': 0.0, 'wz': 1.0, 'head_down': 0.40, 'kick': None}


def _act(obs, mem):
    # ---------------- raw inputs ----------------
    t = obs.get('time_s')
    if t is None:
        t = mem.get('tf', -DT) + DT
    mem['tf'] = t
    x = obs.get('x_m')
    x = 0.0 if x is None else x
    y = obs.get('y_m')
    y = 0.0 if y is None else y
    yaw = obs.get('yaw_rad')
    yaw = 0.0 if yaw is None else yaw
    hd = obs.get('head_down')
    hd = 0.0 if hd is None else hd
    kicking = bool(obs.get('kicking'))
    vis = bool(obs.get('ball_visible'))

    # ---------------- init ----------------
    if 'st' not in mem:
        mem['st'] = 'SEARCH'
        mem['t0'] = t
        mem['stall'] = t
        mem['B'] = None
        mem['nf'] = 0
        mem['tB'] = -99.0
        mem['cand'] = None
        mem['ct'] = -99.0
        mem['cyc'] = 0.0
        mem['pyaw'] = yaw
        mem['px'] = x
        mem['py'] = y
        mem['pt'] = t - DT
        mem['mt'] = 0.0
        mem['foot'] = 0
        mem['spin'] = 1.0
        mem['sp0'] = 0.0
        mem['spin_ref'] = 0.0
        mem['spin_t'] = t
        mem['spin_help'] = 0.0
        mem['spin_bad'] = 0
        mem['bk'] = None
        mem['bn'] = 0
        mem['bdir'] = 1.0
        mem['brest'] = 0
        mem['bx'] = x
        mem['by'] = y
        mem['bw'] = 0.0
        mem['bf0'] = 0.0
        mem['ftgt'] = KF
        mem['ffin'] = False
        mem['rco'] = 0.09
        mem['fco'] = 0.035
        mem['nprog'] = 0
        mem['loops'] = 0
        mem['kt'] = -99.0
        mem['kicks'] = 0
        mem['stage'] = 0
        mem['trn'] = False
        mem['lkt'] = 0

    # ---------------- odometry bookkeeping ----------------
    mem['cyc'] += _w(yaw - mem['pyaw'])
    mem['pyaw'] = yaw
    cyaw = mem['cyc']
    dtr = max(t - mem['pt'], 1e-3)
    spd = math.hypot(x - mem['px'], y - mem['py']) / dtr
    mem['px'] = x
    mem['py'] = y
    mem['pt'] = t

    # ---------------- vision -> world ball estimate ----------------
    if not kicking:
        rf = obs.get('ball_forward_m')
        rl = obs.get('ball_left_m')
        rage = obs.get('ball_age_s')
        if vis and rf is not None and rl is not None and (rage is None or rage <= 0.35):
            rd = math.hypot(rf, rl)
            if 0.03 < rd < MAXD:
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
                    bx0, by0 = mem['B']
                    curd = math.hypot(bx0 - x, by0 - y)
                    er = math.hypot(wx - bx0, wy - by0)
                    if curd < 0.30:
                        gate = 0.10
                    else:
                        gate = min(0.22 + 0.20 * (t - mem['tB']), 0.60)
                    if er <= gate:
                        a = 0.55
                        mem['B'] = (bx0 + a * (wx - bx0), by0 + a * (wy - by0))
                        mem['nf'] = min(mem['nf'] + 1, 9)
                        mem['tB'] = t
                        mem['cand'] = None
                    else:
                        cd = mem['cand']
                        if (cd is not None and (t - mem['ct']) < 2.5 and
                                math.hypot(wx - cd[0], wy - cd[1]) < 0.20):
                            mem['B'] = (wx, wy)
                            mem['nf'] = 2
                            mem['tB'] = t
                            mem['cand'] = None
                        else:
                            mem['cand'] = (wx, wy)
                            mem['ct'] = t

    if mem['B'] is not None:
        dx = mem['B'][0] - x
        dy = mem['B'][1] - y
        cs = math.cos(yaw)
        sn = math.sin(yaw)
        bf = dx * cs + dy * sn
        bl = -dx * sn + dy * cs
        bd = math.hypot(bf, bl)
        bage = t - mem['tB']
    else:
        bf = None
        bl = None
        bd = None
        bage = 99.0

    # ---------------- output helper ----------------
    def out(vx, wz, head, kick=None):
        vx = _c(vx, -0.3, 0.3)
        wz = _c(wz, -1.5, 1.5)
        if abs(vx) > 0.02 or abs(wz) > 0.05:
            mem['mt'] += DT
        return {'vx': vx, 'wz': wz, 'head_down': _c(head, 0.0, 0.6), 'kick': kick}

    def go(s):
        mem['st'] = s
        mem['t0'] = t
        mem['stall'] = t
        mem['bk'] = None
        mem['bn'] = 0
        mem['brest'] = 0
        mem['loops'] = 0
        mem['nprog'] = 0
        mem['trn'] = False
        mem['lkt'] = 0
        mem['stage'] = 0

    def auto():
        if mem['B'] is None:
            mem['sp0'] = cyaw
            go('SEARCH')
        elif bd > 0.52:
            go('WALK')
        else:
            mem['foot'] = 0
            go('FINE')

    # ---------------- kick in progress ----------------
    if kicking:
        mem['mt'] += min(dtr, 3.0)
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    st = mem['st']
    el = t - mem['t0']

    # ---------------- global stall guard ----------------
    if (t - mem['stall']) > 26.0 and st not in ('KICK',):
        mem['B'] = None
        mem['nf'] = 0
        mem['cand'] = None
        mem['sp0'] = cyaw
        mem['spin'] = -mem['spin']
        go('SEARCH')
        return out(0.0, 0.0, 0.42)

    desp = (mem['mt'] > 44.0) or (t > 100.0)
    if desp:
        flo, fhi, llo, lhi = 0.045, 0.122, 0.014, 0.076
    else:
        flo, fhi, llo, lhi = 0.055, 0.105, 0.020, 0.066

    # ================= SEARCH =================
    if st == 'SEARCH':
        if mem['B'] is not None and bage < 1.2:
            go('LOOK')
            return out(0.0, 0.0, _head_for(bd))
        if el < 0.6:
            return out(0.0, 0.0, 0.42)
        head = 0.30 if int((el - 0.6) / 0.6) % 2 == 0 else 0.52
        if (t - mem['spin_t']) > 3.0:
            if abs(cyaw - mem['spin_ref']) < 0.5:
                mem['spin_bad'] += 1
                if mem['spin_bad'] == 1:
                    mem['spin_help'] = 0.15
                else:
                    mem['spin'] = -mem['spin']
                    mem['spin_help'] = 0.0
                    mem['spin_bad'] = 0
            else:
                mem['spin_bad'] = 0
            mem['spin_ref'] = cyaw
            mem['spin_t'] = t
            mem['stall'] = t
        if abs(cyaw - mem['sp0']) > 7.3:
            mem['sp0'] = cyaw
            go('RELOC')
            return out(VX, 0.0, 0.45)
        return out(mem['spin_help'], WZ * mem['spin'], head)

    # ================= RELOCATE (walk somewhere else, then search) =========
    if st == 'RELOC':
        if mem['B'] is not None and bage < 1.0:
            go('LOOK')
            return out(0.0, 0.0, _head_for(bd))
        if el < 3.0:
            return out(VX, 0.0, 0.45 if int(el / 0.8) % 2 == 0 else 0.30)
        mem['spin'] = -mem['spin']
        mem['sp0'] = cyaw
        go('SEARCH')
        return out(0.0, 0.0, 0.42)

    # ================= LOOK (stand still, get a clean fix) =================
    if st == 'LOOK':
        base = _head_for(bd if bd is not None else 0.35)
        if el < 0.8:
            return out(0.0, 0.0, base)
        if mem['B'] is not None and bage < 0.6 and mem['nf'] >= 2:
            auto()
            return out(0.0, 0.0, base)
        if bd is not None and bd < 0.30 and bage < 8.0:
            # too close to be seen: trust odometry and go finish the job
            mem['foot'] = 0
            go('FINE')
            return out(0.0, 0.0, 0.0)
        if (el > 1.3 and bage > 0.8 and bd is not None and
                abs(math.atan2(bl, max(bf, 0.08))) > 0.22 and mem['lkt'] < 3):
            mem['lkt'] += 1
            mem['stall'] = t
            return out(0.0, WZ * (1.0 if bl > 0 else -1.0), base)
        if el > 4.2:
            if mem['B'] is not None and bage < 9.0:
                auto()
                return out(0.0, 0.0, base)
            mem['B'] = None
            mem['nf'] = 0
            mem['cand'] = None
            mem['sp0'] = cyaw
            go('SEARCH')
            return out(0.0, 0.0, 0.42)
        return out(0.0, 0.0, base + (0.09 if int(el / 0.7) % 2 == 0 else -0.09))

    # ================= WALK (long range approach) =================
    if st == 'WALK':
        if mem['B'] is None:
            mem['sp0'] = cyaw
            go('SEARCH')
            return out(0.0, 0.0, 0.42)
        if bd < 0.46:
            go('LOOK')
            return out(0.0, 0.0, _head_for(bd))
        if bage > 3.5 or el > 13.0:
            go('LOOK')
            return out(0.0, 0.0, _head_for(bd))
        if mem['foot'] == 0 and bd < 0.70:
            mem['foot'] = 1 if bl >= -0.01 else -1
        s = mem['foot']
        head = _head_for(bd)
        e = math.atan2(bl - s * KL, max(bf, 0.10))
        if mem['trn']:
            if abs(e) < 0.07:
                mem['trn'] = False
            else:
                mem['stall'] = t
                return out(0.0, WZ * (1.0 if e > 0 else -1.0), head)
        if abs(e) > 0.28:
            mem['trn'] = True
            mem['stall'] = t
            return out(0.0, WZ * (1.0 if e > 0 else -1.0), head)
        wz = 0.0
        if abs(e) > 0.11:
            wz = 0.45 * (1.0 if e > 0 else -1.0)
        mem['stall'] = t
        return out(VX, wz, head)

    # ================= FINE (close range, odometry closed loop) ============
    if st == 'FINE':
        if mem['B'] is None:
            mem['sp0'] = cyaw
            go('SEARCH')
            return out(0.0, 0.0, 0.42)
        if bd > 0.62:
            go('WALK')
            return out(0.0, 0.0, _head_for(bd))
        if mem['foot'] == 0:
            mem['foot'] = 1 if bl >= 0.0 else -1
        s = mem['foot']
        lat = bl * s
        lerr = bl - s * KL
        tol_l = max(0.015, 0.11 * max(bf, 0.05))
        head = 0.0 if bf < 0.27 else _head_for(bd)

        # ---- rest period after a burst: adapt, then decide next tick ----
        if mem['brest'] > 0:
            mem['brest'] -= 1
            if mem['brest'] == 0 and mem['bk'] is not None:
                if mem['bk'] == 'T':
                    if mem['bdir'] * lerr < -0.5 * tol_l:
                        mem['rco'] = _c(mem['rco'] * 1.5, 0.02, 0.30)
                    elif mem['bdir'] * lerr > tol_l:
                        mem['rco'] = _c(mem['rco'] * 0.70, 0.02, 0.30)
                else:
                    mv = math.hypot(x - mem['bx'], y - mem['by'])
                    if mv < 0.02:
                        mem['nprog'] += 1
                    else:
                        mem['nprog'] = 0
                    if mem['ffin']:
                        if bf - KF < -0.012:
                            mem['fco'] = _c(mem['fco'] * 1.5, 0.008, 0.12)
                        elif bf - KF > 0.030 and mv > 0.02:
                            mem['fco'] = _c(mem['fco'] * 0.75, 0.008, 0.12)
                mem['bk'] = None
            return out(0.0, 0.0, head)

        # ---- burst running ----
        if mem['bk'] == 'T':
            if mem['bn'] <= 0 or mem['bdir'] * lerr <= max(bf, 0.05) * mem['rco']:
                mem['bn'] = 0
                mem['brest'] = 3
                return out(0.0, 0.0, head)
            mem['bn'] -= 1
            mem['stall'] = t
            return out(0.0, WZ * mem['bdir'], head)

        if mem['bk'] == 'F':
            if (mem['bn'] <= 0 or bf <= mem['ftgt'] or
                    abs(lerr) > 2.2 * tol_l):
                mem['bn'] = 0
                mem['brest'] = 3
                return out(0.0, 0.0, head)
            mem['bn'] -= 1
            mem['stall'] = t
            return out(VX, 0.0, head)

        # ---- decide ----
        mem['loops'] += 1
        if flo <= bf <= fhi and llo <= lat <= lhi:
            go('SETTLE')
            return out(0.0, 0.0, 0.0)
        if bf < 0.040:
            mem['bx'] = x
            mem['by'] = y
            mem['bw'] = cyaw
            go('BACKUP')
            return out(-VX, 0.0, 0.40)
        if mem['nprog'] >= 2 and bf < 0.18:
            go('SETTLE')
            return out(0.0, 0.0, 0.0)
        if mem['loops'] > 14 or el > 17.0:
            if bf < 0.17:
                go('SETTLE')
                return out(0.0, 0.0, 0.0)
            mem['bx'] = x
            mem['by'] = y
            mem['bw'] = cyaw
            go('BACKUP')
            return out(-VX, 0.0, 0.40)
        if abs(lerr) > tol_l:
            mem['bk'] = 'T'
            mem['bn'] = 10
            mem['bdir'] = 1.0 if lerr > 0 else -1.0
            mem['stall'] = t
            return out(0.0, WZ * mem['bdir'], head)
        if bf - KF > max(0.022, mem['fco']):
            mem['bk'] = 'F'
            mem['bn'] = 14
            mem['bx'] = x
            mem['by'] = y
            mem['bf0'] = bf
            inter = 0.55 * bf
            fin = KF + mem['fco']
            if inter > fin + 0.02:
                mem['ftgt'] = inter
                mem['ffin'] = False
            else:
                mem['ftgt'] = fin
                mem['ffin'] = True
            mem['stall'] = t
            return out(VX, 0.0, head)
        go('SETTLE')
        return out(0.0, 0.0, 0.0)

    # ================= SETTLE (stop, level head, then kick) ================
    if st == 'SETTLE':
        bs = obs.get('ball_speed_mps')
        moving = (vis and bs is not None and bs > 0.10)
        if moving and el < 3.0:
            return out(0.0, 0.0, 0.0)
        if (el >= 1.0 and hd <= 0.06 and spd < 0.035) or el > 3.2:
            s = mem['foot'] if mem['foot'] != 0 else 1
            mem['kt'] = t
            mem['kicks'] += 1
            go('KICK')
            mem['kt'] = t
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0,
                    'kick': 'left' if s > 0 else 'right'}
        return out(0.0, 0.0, 0.0)

    # ================= KICK =================
    if st == 'KICK':
        s = mem['foot'] if mem['foot'] != 0 else 1
        if (t - mem['kt']) >= 1.2:
            mem['B'] = None
            mem['nf'] = 0
            mem['cand'] = None
            mem['foot'] = 0
            go('POST')
            return out(0.0, 0.0, 0.32)
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0,
                'kick': 'left' if s > 0 else 'right'}

    # ================= POST KICK (re-acquire and try again) ================
    if st == 'POST':
        if mem['B'] is not None and bage < 1.0 and bd > 0.14:
            mem['foot'] = 0
            auto()
            return out(0.0, 0.0, _head_for(bd))
        if el < 2.6:
            return out(0.0, 0.0, 0.28 if int(el / 0.8) % 2 == 0 else 0.52)
        mem['bx'] = x
        mem['by'] = y
        mem['bw'] = cyaw
        go('BACKUP')
        return out(-VX, 0.0, 0.42)

    # ================= BACKUP (gain distance; reverse gait may not work) ===
    if st == 'BACKUP':
        head = 0.42
        if mem['B'] is not None and bage < 0.8 and bd is not None and bd > 0.32:
            mem['foot'] = 0
            auto()
            return out(0.0, 0.0, _head_for(bd))
        stg = mem['stage']
        if stg == 0:
            if el < 1.4:
                return out(-VX, 0.0, head)
            if math.hypot(x - mem['bx'], y - mem['by']) > 0.07:
                mem['stage'] = 9
                mem['t0'] = t
                mem['stall'] = t
                return out(0.0, 0.0, head)
            mem['stage'] = 1
            mem['bw'] = cyaw
            mem['t0'] = t
            mem['stall'] = t
            return out(0.0, WZ, head)
        if stg == 1:
            if abs(cyaw - mem['bw']) < 2.9 and el < 9.0:
                return out(0.0, WZ, head)
            mem['stage'] = 2
            mem['t0'] = t
            mem['bx'] = x
            mem['by'] = y
            mem['stall'] = t
            return out(VX, 0.0, head)
        if stg == 2:
            if math.hypot(x - mem['bx'], y - mem['by']) < 0.26 and el < 6.0:
                return out(VX, 0.0, head)
            mem['stage'] = 3
            mem['t0'] = t
            mem['bw'] = cyaw
            mem['stall'] = t
            return out(0.0, WZ, head)
        if stg == 3:
            if abs(cyaw - mem['bw']) < 2.9 and el < 9.0:
                return out(0.0, WZ, head)
            mem['stage'] = 9
            mem['t0'] = t
            mem['stall'] = t
            return out(0.0, 0.0, head)
        # stage 9: settle and look
        if el < 0.8:
            return out(0.0, 0.0, head)
        if mem['B'] is not None and bage < 12.0:
            mem['foot'] = 0
            auto()
            return out(0.0, 0.0, head)
        mem['sp0'] = cyaw
        go('SEARCH')
        return out(0.0, 0.0, 0.42)

    # ---------------- fallback ----------------
    mem['sp0'] = cyaw
    go('SEARCH')
    return out(0.0, 0.0, 0.42)
