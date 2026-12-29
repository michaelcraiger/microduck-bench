import math

DT = 0.2
VXF = 0.30          # only near-full commands actually move this gait
WZF = 1.50
KF = 0.085          # target ball_forward at kick   (window ~0.06..0.10)
KL = 0.042          # target |ball_left| at kick     (window ~0.02..0.065)
MAXD = 1.35         # sightings further than this are rejected as spurious
VERIFY_F = 0.32     # stop here for a clean, standing sighting before going blind


def _c(v, lo, hi):
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def _wrap(a):
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


def _head_for(d):
    if d is None:
        return 0.40
    return _c(math.atan2(0.165, max(d, 0.10)) + 0.10, 0.15, 0.60)


def _prog(st, x, y, cyaw, kind):
    """Signed progress of the current pulse, positive = toward the goal."""
    if kind == 'F':
        return st['dir'] * ((x - st['x0']) * math.cos(st['yaw0']) +
                            (y - st['y0']) * math.sin(st['yaw0']))
    return st['dir'] * (cyaw - st['w0'])


def _drive(mem, x, y, cyaw, yaw, kind, rem, maxn=22):
    """Pulsed, odometry-closed-loop move.  kind 'F' (forward) or 'R' (turn).
    `rem` is the live signed remaining error, recomputed by the caller every
    step.  Returns (vx, wz, 'busy'|'done')."""
    st = mem['dv']
    if st['k'] != kind:
        prev = st['ph']
        st['k'] = kind
        st['stop'] = None
        if prev == 'on':
            st['ph'] = 'off'
            st['n'] = 2
            return 0.0, 0.0, 'busy'
        st['ph'] = 'idle'

    if kind == 'F':
        tol, coast, per = 0.012, mem['co_f'], mem['mpp']
    else:
        tol, coast, per = 0.045, mem['co_r'], mem['rpp']

    if st['ph'] == 'on':
        if st['dir'] * rem <= coast + tol or st['n'] <= 0:
            st['ph'] = 'off'
            st['n'] = 3
            st['stop'] = _prog(st, x, y, cyaw, kind)
            return 0.0, 0.0, 'busy'
        st['n'] -= 1
        st['used'] += 1
        if kind == 'F':
            return VXF * st['dir'], 0.0, 'busy'
        return 0.0, WZF * st['dir'], 'busy'

    if st['ph'] == 'off':
        st['n'] -= 1
        if st['n'] <= 0:
            if st['stop'] is not None:
                p = _prog(st, x, y, cyaw, kind)
                u = max(1, st['used'])
                if kind == 'F':
                    if p > 0.005:
                        mem['mpp'] = _c(0.6 * mem['mpp'] + 0.4 * (p / u), 0.008, 0.09)
                        mem['stuck_f'] = 0
                    else:
                        mem['mpp'] = max(0.008, mem['mpp'] * 0.5)
                        if u >= 3:
                            mem['stuck_f'] += 1
                            if mem['stuck_f'] >= 2:
                                mem['wobble'] = True
                    mem['co_f'] = _c(0.6 * mem['co_f'] + 0.4 * max(p - st['stop'], 0.0),
                                     0.0, 0.06)
                else:
                    if p > 0.02:
                        mem['rpp'] = _c(0.6 * mem['rpp'] + 0.4 * (p / u), 0.03, 0.35)
                    else:
                        mem['rpp'] = max(0.03, mem['rpp'] * 0.5)
                    mem['co_r'] = _c(0.6 * mem['co_r'] + 0.4 * max(p - st['stop'], 0.0),
                                     0.0, 0.18)
                st['stop'] = None
            st['ph'] = 'idle'
        return 0.0, 0.0, 'busy'

    # idle -> maybe start a new pulse
    if abs(rem) <= tol:
        return 0.0, 0.0, 'done'
    st['dir'] = 1.0 if rem > 0 else -1.0
    st['x0'] = x
    st['y0'] = y
    st['w0'] = cyaw
    st['yaw0'] = yaw
    st['used'] = 1
    n = int(abs(rem) / max(per, 1e-4))
    st['n'] = max(0, min(n, maxn) - 1)
    st['ph'] = 'on'
    if kind == 'F':
        return VXF * st['dir'], 0.0, 'busy'
    return 0.0, WZF * st['dir'], 'busy'


def act(obs, mem):
    # ---------------- observations ----------------
    t = obs.get('time_s')
    if t is None:
        t = mem.get('tf', 0.0) + DT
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

    # ---------------- init ----------------
    if 'ph' not in mem:
        mem['ph'] = 'S'
        mem['t0'] = t
        mem['ex'] = x
        mem['ey'] = y
        mem['B'] = None
        mem['Bpre'] = None
        mem['nfix'] = 0
        mem['tfix'] = -99.0
        mem['rej'] = None
        mem['rej_t'] = -99.0
        mem['foot'] = 0
        mem['spin'] = 1.0
        mem['spin0'] = 0.0
        mem['cyaw'] = 0.0
        mem['pyaw'] = yaw
        mem['px'] = x
        mem['py'] = y
        mem['mpp'] = 0.030
        mem['rpp'] = 0.13
        mem['co_f'] = 0.025
        mem['co_r'] = 0.07
        mem['mt'] = 0.0
        mem['kicks'] = 0
        mem['stuck_f'] = 0
        mem['wobble'] = False
        mem['sub'] = 0
        mem['dv'] = {'k': None, 'ph': 'idle', 'n': 0, 'dir': 1.0, 'used': 0,
                     'x0': x, 'y0': y, 'w0': 0.0, 'yaw0': yaw, 'stop': None}

    mem['cyaw'] += _wrap(yaw - mem['pyaw'])
    mem['pyaw'] = yaw
    cyaw = mem['cyaw']
    spd = math.hypot(x - mem['px'], y - mem['py']) / DT
    mem['px'] = x
    mem['py'] = y

    # ---------------- ball estimate (world frame, outlier gated) -------------
    vis = bool(obs.get('ball_visible'))
    of = obs.get('ball_forward_m')
    ol = obs.get('ball_left_m')
    age = obs.get('ball_age_s')
    if vis and of is not None and ol is not None and (age is None or age <= 0.35):
        od = math.hypot(of, ol)
        if 0.04 < od < MAXD:
            cs = math.cos(yaw)
            sn = math.sin(yaw)
            cx = x + of * cs - ol * sn
            cy = y + of * sn + ol * cs
            got = False
            if mem['B'] is None:
                mem['B'] = (cx, cy)
                mem['nfix'] = 1
                got = True
            else:
                e = math.hypot(cx - mem['B'][0], cy - mem['B'][1])
                gate = 0.16 + 0.10 * min(6.0, t - mem['tfix'])
                if e <= gate:
                    w = 0.55
                    mem['B'] = (mem['B'][0] + w * (cx - mem['B'][0]),
                                mem['B'][1] + w * (cy - mem['B'][1]))
                    mem['nfix'] = min(mem['nfix'] + 1, 9)
                    got = True
                else:
                    r = mem['rej']
                    if (r is not None and t - mem['rej_t'] < 3.0 and
                            math.hypot(cx - r[0], cy - r[1]) < 0.18):
                        mem['B'] = (cx, cy)      # consistent new cluster: ball moved
                        mem['nfix'] = 2
                        got = True
                    mem['rej'] = (cx, cy)
                    mem['rej_t'] = t
            if got:
                mem['tfix'] = t

    if mem['B'] is not None:
        dx = mem['B'][0] - x
        dy = mem['B'][1] - y
        cs = math.cos(yaw)
        sn = math.sin(yaw)
        f = dx * cs + dy * sn
        l = -dx * sn + dy * cs
        d = math.hypot(f, l)
        bear = math.atan2(l, f)
    else:
        f = l = d = None
        bear = 0.0

    # ---------------- kick in progress ----------------
    if kicking:
        mem['mt'] += DT
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    desperate = mem['mt'] > 42.0 or t > 85.0
    if desperate:
        f_lo, f_hi, l_lo, l_hi = 0.042, 0.122, 0.012, 0.074
    else:
        f_lo, f_hi, l_lo, l_hi = 0.055, 0.105, 0.020, 0.064

    def out(vx, wz, head, kick=None):
        vx = _c(vx, -0.3, 0.3)
        wz = _c(wz, -1.5, 1.5)
        if mem['wobble'] and abs(vx) > 0.02 and abs(wz) < 0.05:
            wz = 0.35 if int(round(t / DT)) % 2 == 0 else -0.35
        if abs(vx) > 0.02 or abs(wz) > 0.05:
            mem['mt'] += DT
        return {'vx': vx, 'wz': wz, 'head_down': _c(head, 0.0, 0.6), 'kick': kick}

    def go(p):
        mem['ph'] = p
        mem['t0'] = t
        mem['ex'] = x
        mem['ey'] = y
        mem['sub'] = 0
        mem['dv']['k'] = None
        mem['dv']['ph'] = 'idle'
        mem['dv']['stop'] = None

    ph = mem['ph']
    el = t - mem['t0']

    # ================= SEARCH (no estimate at all) =================
    if ph == 'S':
        if mem['B'] is not None and mem['nfix'] >= 2:
            mem['foot'] = 0
            go('A')
            return out(0.0, 0.0, _head_for(d))
        head = 0.30 if int(el / 1.4) % 2 == 0 else 0.52
        if abs(cyaw - mem['spin0']) > 13.5:
            go('X')
            return out(0.0, WZF * mem['spin'], head)
        return out(0.0, WZF * mem['spin'], head)

    # ================= RELOCATE (seen nothing in two full turns) ============
    if ph == 'X':
        if mem['B'] is not None and mem['nfix'] >= 2:
            mem['foot'] = 0
            go('A')
            return out(0.0, 0.0, _head_for(d))
        if el < 1.4:
            return out(0.0, WZF * mem['spin'], 0.40)
        if el < 4.0:
            return out(VXF, 0.0, 0.45)
        mem['spin0'] = cyaw
        mem['spin'] = -mem['spin']
        go('S')
        return out(0.0, 0.0, 0.42)

    # ================= APPROACH =================
    if ph == 'A':
        if mem['B'] is None:
            mem['spin0'] = cyaw
            go('S')
            return out(0.0, 0.0, 0.42)
        if d > 1.25 or (t - mem['tfix'] > 11.0 and d > 0.36):
            mem['B'] = None
            mem['nfix'] = 0
            mem['spin0'] = cyaw
            go('S')
            return out(0.0, 0.0, 0.42)
        if mem['foot'] == 0 and d < 0.60:
            mem['foot'] = 1 if l >= -0.01 else -1
        s = mem['foot'] if mem['foot'] != 0 else (1 if l >= 0.0 else -1)
        head = _head_for(d)
        btar = math.asin(_c(s * KL / max(d, 0.05), -0.99, 0.99))
        eth = _wrap(bear - btar)
        tol_r = 0.13 if d > 0.45 else 0.08
        if abs(eth) > tol_r:
            vx, wz, stt = _drive(mem, x, y, cyaw, yaw, 'R', eth)
            if stt != 'done':
                return out(vx, wz, head)
        rem_f = f - VERIFY_F
        if rem_f > 0.012:
            vx, wz, stt = _drive(mem, x, y, cyaw, yaw, 'F', rem_f)
            if stt != 'done':
                return out(vx, wz, head)
        go('V')
        return out(0.0, 0.0, head)

    # ================= VERIFY (stand still, grab a clean close fix) =========
    if ph == 'V':
        base = _head_for(d if d is not None else 0.32)
        if el < 1.0:
            return out(0.0, 0.0, base)
        if mem['B'] is not None and mem['nfix'] >= 2 and (t - mem['tfix']) < 1.2:
            go('F')
            return out(0.0, 0.0, base)
        if el > 4.2:
            if mem['B'] is not None and (t - mem['tfix']) < 9.0:
                go('F')
            else:
                mem['B'] = None
                mem['nfix'] = 0
                mem['spin0'] = cyaw
                go('S')
            return out(0.0, 0.0, 0.42)
        return out(0.0, 0.0, 0.60 if int(el / 0.8) % 2 == 0 else 0.44)

    # ================= FINE (align, creep, stays visual while it can) =======
    if ph == 'F':
        if mem['B'] is None:
            mem['spin0'] = cyaw
            go('S')
            return out(0.0, 0.0, 0.42)
        if d > 0.48:                      # ball ran away / bad fix
            mem['foot'] = 0
            go('A')
            return out(0.0, 0.0, _head_for(d))
        s = mem['foot'] if mem['foot'] != 0 else (1 if l >= 0.0 else -1)
        mem['foot'] = s
        head = _head_for(max(d, 0.12))
        if f < 0.040:                     # overshot / standing on top of it
            go('B')
            return out(0.0, 0.0, 0.30)
        lat = l * s
        if f_lo <= f <= f_hi and l_lo <= lat <= l_hi:
            go('T')
            return out(0.0, 0.0, 0.0)
        if el > (9.0 if desperate else 20.0):
            if f < 0.15:
                go('T')
                return out(0.0, 0.0, 0.0)
            mem['foot'] = 0
            go('A')
            return out(0.0, 0.0, head)
        btar = math.asin(_c(s * KL / max(d, 0.05), -0.99, 0.99))
        eth = _wrap(bear - btar)
        if abs(eth) > 0.055:
            vx, wz, stt = _drive(mem, x, y, cyaw, yaw, 'R', eth, maxn=6)
            if stt != 'done':
                return out(vx, wz, head)
        tgt = 0.17 if f > 0.215 else KF   # two-stage so alignment is re-done close in
        rem_f = f - tgt
        if rem_f > 0.014:
            vx, wz, stt = _drive(mem, x, y, cyaw, yaw, 'F', rem_f, maxn=8)
            if stt != 'done':
                return out(vx, wz, head)
        if f <= f_hi:
            go('T')
            return out(0.0, 0.0, 0.0)
        return out(0.0, 0.0, head)

    # ================= BACK OFF =================
    if ph == 'B':
        moved = math.hypot(x - mem['ex'], y - mem['ey'])
        if el < 1.8:
            return out(-VXF, 0.0, 0.35)
        if moved > 0.06 or el > 9.6:
            mem['foot'] = 0
            go('A')
            return out(0.0, 0.0, 0.42)
        # reverse gait does nothing: turn around, walk away, turn back
        if el < 4.4:
            return out(0.0, WZF, 0.35)
        if el < 6.8:
            return out(VXF, 0.0, 0.35)
        return out(0.0, WZF, 0.35)

    # ================= SETTLE (level head, stop) =================
    if ph == 'T':
        ready = el >= 1.2 and hd < 0.07 and spd < 0.035
        if ready or el > 3.6:
            mem['Bpre'] = mem['B']
            mem['kicks'] += 1
            s = mem['foot'] if mem['foot'] != 0 else 1
            go('K')
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0,
                    'kick': 'left' if s > 0 else 'right'}
        return out(0.0, 0.0, 0.0)

    # ================= KICK =================
    if ph == 'K':
        s = mem['foot'] if mem['foot'] != 0 else 1
        if el >= 1.0:
            mem['B'] = None
            mem['nfix'] = 0
            mem['rej'] = None
            mem['foot'] = 0
            go('P')
            return out(0.0, 0.0, 0.36)
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0,
                'kick': 'left' if s > 0 else 'right'}

    # ================= POST-KICK (re-acquire, then try again) ===============
    if ph == 'P':
        if mem['B'] is not None and mem['nfix'] >= 2:
            mem['foot'] = 0
            go('A')
            return out(0.0, 0.0, _head_for(d))
        if el < 2.6:
            return out(0.0, 0.0, 0.30 if int(el / 0.7) % 2 == 0 else 0.48)
        if mem.get('Bpre') is not None:
            # never saw it again: it is probably still right at our feet
            mem['B'] = mem['Bpre']
            mem['nfix'] = 2
            mem['tfix'] = t
            mem['Bpre'] = None
            go('B')
            return out(0.0, 0.0, 0.35)
        mem['spin0'] = cyaw
        go('S')
        return out(0.0, 0.0, 0.42)

    mem['spin0'] = cyaw
    go('S')
    return out(0.0, 0.0, 0.42)
