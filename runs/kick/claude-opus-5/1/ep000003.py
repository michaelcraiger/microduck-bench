import math

DT = 0.2
CAM_H = 0.165          # camera height above ball centre (m)
KICK_F = 0.085         # desired ball forward offset at kick
KICK_L = 0.045         # desired ball lateral offset (magnitude) at kick
F_LO, F_HI = 0.045, 0.125
L_LO, L_HI = 0.016, 0.078

# The previous version proved that vx=0.20 and wz=0.75 move the robot *not at all*
# (odometry frozen for 120 s).  So every command below is issued at (near) full
# magnitude, and effectiveness is measured from odometry; if a command shape does
# nothing we escalate to the next shape.
FWD_VARS = [(0.30, 0.0), (0.30, 0.25), (0.30, -0.25), (0.26, 0.0), (0.30, 0.55)]
TRN_VARS = [(0.0, 1.50), (0.12, 1.50), (0.26, 1.50), (0.0, 1.05),
            (-0.16, 1.50), (0.30, 1.20)]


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
    """Camera pitch that puts the ball in frame (more tilt also clears the beak)."""
    if d is None:
        return 0.45
    return _c(math.atan2(CAM_H, max(d, 0.10)) + 0.10, 0.15, 0.60)


def _emit(mem, vx, wz, head, kick=None):
    vx = _c(vx, -0.3, 0.3)
    wz = _c(wz, -1.5, 1.5)
    if mem.get('pvx', 0.0) * vx < -0.02:      # never reverse instantly
        vx = 0.0
    mem['pvx'] = vx
    if abs(vx) > 0.01 or abs(wz) > 0.01:
        mem['mt'] = mem.get('mt', 0.0) + DT
    return {'vx': vx, 'wz': wz, 'head_down': _c(head, 0.0, 0.6), 'kick': kick}


def _track(mem, mode, t, x, y, cyaw):
    """Detect 'command does nothing' and rotate to another command shape."""
    st = mem['trk']
    if st['m'] != mode:
        st['m'] = mode
        st['t'] = t
        st['x'] = x
        st['y'] = y
        st['w'] = cyaw
        return
    if mode is None or (t - st['t']) < 2.4:
        return
    dd = math.hypot(x - st['x'], y - st['y'])
    dw = abs(cyaw - st['w'])
    if mode == 'T':
        ok = dw > 0.25
        key, n = 'var_T', len(TRN_VARS)
    else:
        ok = dd > 0.06
        key, n = 'var_F', len(FWD_VARS)
    if not ok:
        mem[key] = (mem.get(key, 0) + 1) % n
    st['t'] = t
    st['x'] = x
    st['y'] = y
    st['w'] = cyaw


def _turn_cmd(mem, direction):
    v = TRN_VARS[mem.get('var_T', 0) % len(TRN_VARS)]
    return (v[0], v[1] * direction)


def _fwd_cmd(mem):
    v = FWD_VARS[mem.get('var_F', 0) % len(FWD_VARS)]
    return (v[0], v[1])


def _pt(mem, cyaw, err):
    """Pulsed in-place turn (ON n steps / OFF 3) with learned rad-per-step."""
    dr = 1.0 if err > 0 else -1.0
    st = mem.get('pt_st')
    if st == 'on':
        if mem['pt_n'] <= 0:
            mem['pt_st'] = 'off'
            mem['pt_n'] = 3
            return (0.0, 0.0)
        mem['pt_n'] -= 1
        return (0.0, 1.5 * dr)
    if st == 'off':
        if mem['pt_n'] <= 0:
            dy = abs(cyaw - mem.get('pt_y0', cyaw))
            n = max(1, mem.get('pt_used', 1))
            if dy > 0.03:
                mem['pt_w'] = 0.6 * mem.get('pt_w', 0.2) + 0.4 * (dy / n)
            else:
                mem['pt_w'] = max(0.5 * mem.get('pt_w', 0.2), 0.02)
            mem['pt_st'] = None
            mem['pt_cnt'] = mem.get('pt_cnt', 0) + 1
            return (0.0, 0.0)
        mem['pt_n'] -= 1
        return (0.0, 0.0)
    w = max(mem.get('pt_w', 0.20), 0.02)
    n = max(1, min(int(round(abs(err) / w)), 12))
    mem['pt_st'] = 'on'
    mem['pt_n'] = n - 1
    mem['pt_used'] = n
    mem['pt_y0'] = cyaw
    return (0.0, 1.5 * dr)


def _pf(mem, x, y, need):
    """Pulsed straight move (ON n steps / OFF 4) with learned m-per-step."""
    dr = 1.0 if need > 0 else -1.0
    st = mem.get('pf_st')
    if st == 'on':
        if mem['pf_n'] <= 0:
            mem['pf_st'] = 'off'
            mem['pf_n'] = 4
            return (0.0, 0.0)
        mem['pf_n'] -= 1
        return (0.30 * dr, 0.0)
    if st == 'off':
        if mem['pf_n'] <= 0:
            dd = math.hypot(x - mem.get('pf_x0', x), y - mem.get('pf_y0', y))
            n = max(1, mem.get('pf_used', 1))
            if dd > 0.012:
                mem['pf_v'] = 0.6 * mem.get('pf_v', 0.05) + 0.4 * (dd / n)
            else:
                mem['pf_v'] = max(0.5 * mem.get('pf_v', 0.05), 0.008)
            mem['pf_st'] = None
            mem['pf_cnt'] = mem.get('pf_cnt', 0) + 1
            return (0.0, 0.0)
        mem['pf_n'] -= 1
        return (0.0, 0.0)
    v = max(mem.get('pf_v', 0.05), 0.008)
    n = max(1, min(int(round(abs(need) / v)), 10))
    mem['pf_st'] = 'on'
    mem['pf_n'] = n - 1
    mem['pf_used'] = n
    mem['pf_x0'] = x
    mem['pf_y0'] = y
    return (0.30 * dr, 0.0)


def act(obs, mem):
    # ---------------- observations ----------------
    t = obs.get('time_s')
    if t is None:
        t = mem.get('tf', 0.0) + DT
    mem['tf'] = t

    vis = bool(obs.get('ball_visible'))
    f = obs.get('ball_forward_m')
    l = obs.get('ball_left_m')
    age = obs.get('ball_age_s')
    kicking = bool(obs.get('kicking'))
    hd = obs.get('head_down')
    hd = 0.0 if hd is None else hd
    x = obs.get('x_m')
    x = 0.0 if x is None else x
    y = obs.get('y_m')
    y = 0.0 if y is None else y
    yaw = obs.get('yaw_rad')
    yaw = 0.0 if yaw is None else yaw

    # ---------------- init ----------------
    if 'ph' not in mem:
        mem['ph'] = 'search'
        mem['t0'] = t
        mem['mt'] = 0.0
        mem['foot'] = 0
        mem['coast'] = 0.09
        mem['var_F'] = 0
        mem['var_T'] = 0
        mem['spin'] = 1.0
        mem['cyaw'] = 0.0
        mem['pyaw'] = yaw
        mem['px'] = x
        mem['py'] = y
        mem['sp'] = 0.0
        mem['seen'] = False
        mem['smode'] = 'fast'
        mem['srev'] = 0.0
        mem['trk'] = {'m': None, 't': t, 'x': x, 'y': y, 'w': 0.0}
        mem['pvx'] = 0.0
        mem['pt_w'] = 0.20
        mem['pf_v'] = 0.05
        mem['pre'] = None
        mem['kick_t'] = -99.0
        mem['kick_seen'] = False
        mem['kicks'] = 0
        mem['adjr_n'] = 0
        mem['adjf_n'] = 0
        mem['settles'] = 0
        mem['stop_dist'] = None

    mem['cyaw'] += _wrap(yaw - mem['pyaw'])
    mem['pyaw'] = yaw
    mem['sp'] = math.hypot(x - mem['px'], y - mem['py']) / DT
    mem['px'] = x
    mem['py'] = y
    cyaw = mem['cyaw']

    have = (f is not None) and (l is not None)
    if vis:
        age_eff = 0.0
    elif age is None:
        age_eff = 99.0
    else:
        age_eff = age
    d = math.hypot(f, l) if have else None
    fresh = have and age_eff < 0.8

    if fresh:
        mem['seen'] = True
        mem['ball_w'] = (x + f * math.cos(yaw) - l * math.sin(yaw),
                         y + f * math.sin(yaw) + l * math.cos(yaw))
        mem['ball_w_t'] = t

    def go(p):
        mem['ph'] = p
        mem['t0'] = t
        mem['pt_st'] = None
        mem['pf_st'] = None
        mem['pt_cnt'] = 0
        mem['pf_cnt'] = 0

    # ---------------- kick in progress ----------------
    if kicking:
        mem['kick_seen'] = True
        mem['mt'] = mem.get('mt', 0.0) + DT
        mem['pvx'] = 0.0
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    # ---------------- success check (ball displaced far enough) ----------------
    pre = mem.get('pre')
    if pre is not None and fresh and t > mem['kick_t'] + 1.0:
        bw = mem['ball_w']
        if math.hypot(bw[0] - pre[0], bw[1] - pre[1]) >= 0.33:
            mem['ph'] = 'done'

    ph = mem['ph']
    el = t - mem['t0']
    desperate = (mem['mt'] > 40.0) or (t > 90.0)
    if desperate:
        fl, fh, ll, lh = 0.030, 0.150, 0.004, 0.095
    else:
        fl, fh, ll, lh = F_LO, F_HI, L_LO, L_HI

    # ================= DONE =================
    if ph == 'done':
        _track(mem, None, t, x, y, cyaw)
        return _emit(mem, 0.0, 0.0, 0.30)

    # ================= SEARCH =================
    if ph == 'search':
        if have and (vis or age_eff < 2.5):
            mem['foot'] = 0
            go('go')
            return _emit(mem, 0.0, 0.0, _head_for(d))
        if have and age_eff < 20.0 and el < 0.3:
            mem['spin'] = 1.0 if l >= 0.0 else -1.0

        if mem['smode'] == 'fast':
            _track(mem, 'T', t, x, y, cyaw)
            if abs(cyaw - mem['srev']) > 9.5 or el > 22.0:
                mem['smode'] = 'stare'
                mem['srev'] = cyaw
                mem['st_look'] = False
                mem['st_mark'] = cyaw
                mem['st_i'] = 0
                mem['t0'] = t
            head = 0.38 if int(el / 1.5) % 2 == 0 else 0.56
            vxc, wzc = _turn_cmd(mem, mem['spin'])
            return _emit(mem, vxc, wzc, head)

        if mem['smode'] == 'back':
            if el > 2.0 or mem['sp'] < 0.005 and el > 3.0:
                mem['smode'] = 'stare'
                mem['st_look'] = False
                mem['st_mark'] = cyaw
                mem['srev'] = cyaw
                mem['t0'] = t
            return _emit(mem, -0.28, 0.0, 0.45)

        # stare mode: turn ~0.45 rad, stop and look
        head = 0.38 if mem.get('st_i', 0) % 2 == 0 else 0.56
        if mem.get('st_look'):
            if el > 1.2:
                mem['st_look'] = False
                mem['st_mark'] = cyaw
                mem['st_i'] = mem.get('st_i', 0) + 1
                mem['t0'] = t
            _track(mem, None, t, x, y, cyaw)
            return _emit(mem, 0.0, 0.0, head)
        _track(mem, 'T', t, x, y, cyaw)
        if abs(cyaw - mem['st_mark']) > 0.45 or el > 5.0:
            mem['st_look'] = True
            mem['t0'] = t
            return _emit(mem, 0.0, 0.0, head)
        if abs(cyaw - mem['srev']) > 7.0:
            mem['smode'] = 'back'
            mem['t0'] = t
            return _emit(mem, 0.0, 0.0, 0.45)
        vxc, wzc = _turn_cmd(mem, mem['spin'])
        return _emit(mem, vxc, wzc, head)

    # ================= BACK OFF =================
    if ph == 'back':
        moved = math.hypot(x - mem.get('bx', x), y - mem.get('by', y))
        if moved >= mem.get('bd', 0.2) or el > 5.0:
            go(mem.get('bnext', 'go'))
            return _emit(mem, 0.0, 0.0, _head_for(d))
        _track(mem, None, t, x, y, cyaw)
        return _emit(mem, -0.30, 0.0, _head_for(d))

    # ================= GO (aim + walk to the kick spot) =================
    if ph == 'go':
        if not have:
            go('search')
            return _emit(mem, 0.0, 0.0, 0.45)
        if (not vis) and age_eff > 9.0 and d > 0.40:
            go('search')
            return _emit(mem, 0.0, 0.0, 0.45)

        if mem['foot'] == 0 and d < 0.45:
            mem['foot'] = 1 if l >= -0.005 else -1
        s = mem['foot']
        tx = f - KICK_F
        ty = l - s * KICK_L
        dist = math.hypot(tx, ty)
        head = _head_for(d) if d > 0.30 else 0.0

        if tx < -0.05:                      # we are past the ball
            mem['bx'] = x
            mem['by'] = y
            mem['bd'] = 0.22
            mem['bnext'] = 'go'
            mem['foot'] = 0
            go('back')
            return _emit(mem, -0.30, 0.0, head)

        if dist <= max(mem['coast'], 0.035):
            mem['stop_dist'] = dist
            go('settle')
            return _emit(mem, 0.0, 0.0, 0.0)

        bear = math.atan2(ty, max(tx, 0.02))
        if dist > 0.40:
            thr = 0.28
        elif dist > 0.22:
            thr = 0.17
        else:
            thr = 0.11

        if abs(bear) > thr:
            if abs(bear) > 0.55:
                _track(mem, 'T', t, x, y, cyaw)
                vxc, wzc = _turn_cmd(mem, 1.0 if bear > 0 else -1.0)
                return _emit(mem, vxc, wzc, head)
            _track(mem, None, t, x, y, cyaw)
            vxc, wzc = _pt(mem, cyaw, bear)
            return _emit(mem, vxc, wzc, head)

        mem['pt_st'] = None
        _track(mem, 'F', t, x, y, cyaw)
        vxc, wzc = _fwd_cmd(mem)
        return _emit(mem, vxc, wzc, head)

    # ================= SETTLE / DECIDE =================
    if ph == 'settle':
        _track(mem, None, t, x, y, cyaw)
        if (el < 1.0 or hd > 0.06 or mem['sp'] > 0.04) and el < 3.5:
            return _emit(mem, 0.0, 0.0, 0.0)
        if not have:
            go('search')
            return _emit(mem, 0.0, 0.0, 0.45)

        s = mem['foot'] if mem['foot'] != 0 else (1 if l >= 0 else -1)
        # pick the foot needing the least correction
        best = None
        for c in (1, -1):
            lat = l * c
            inw = 1 if (ll <= lat <= lh) else 0
            rot = abs((l - c * KICK_L) / max(f, 0.05))
            sc = (-inw, rot)
            if best is None or sc < best[0]:
                best = (sc, c)
        s = best[1]
        mem['foot'] = s
        lat = l * s

        # learn the coasting distance
        if mem.get('stop_dist') is not None:
            cur = math.hypot(f - KICK_F, l - s * KICK_L)
            trav = mem['stop_dist'] - cur
            if -0.05 < trav < 0.35:
                mem['coast'] = _c(0.6 * mem['coast'] + 0.4 * max(trav, 0.0),
                                  0.03, 0.22)
            mem['stop_dist'] = None

        mem['settles'] = mem.get('settles', 0) + 1
        force = desperate and mem['settles'] > 6

        if (fl <= f <= fh and ll <= lat <= lh) or (force and f <= 0.16):
            mem['pre'] = mem.get('ball_w')
            mem['kick_t'] = t
            mem['kick_seen'] = False
            mem['kicks'] += 1
            go('kick')
            mem['pvx'] = 0.0
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0,
                    'kick': 'left' if s > 0 else 'right'}

        if f > fh:
            if f > 0.22 or abs(l) > 0.16 or mem['adjf_n'] > 4:
                mem['foot'] = 0
                go('go')
                return _emit(mem, 0.0, 0.0, _head_for(d))
            mem['adjf_n'] += 1
            go('adjf')
            return _emit(mem, 0.0, 0.0, 0.0)

        if f < fl:
            mem['bx'] = x
            mem['by'] = y
            mem['bd'] = 0.22
            mem['bnext'] = 'go'
            mem['foot'] = 0
            go('back')
            return _emit(mem, -0.30, 0.0, 0.0)

        # forward ok, lateral wrong
        th = (l - s * KICK_L) / max(f, 0.05)
        if abs(th) <= 1.0 and mem['adjr_n'] < 3:
            mem['adjr_n'] += 1
            go('adjr')
            return _emit(mem, 0.0, 0.0, 0.0)
        mem['bx'] = x
        mem['by'] = y
        mem['bd'] = 0.25
        mem['bnext'] = 'go'
        mem['foot'] = 0
        mem['adjr_n'] = 0
        go('back')
        return _emit(mem, -0.30, 0.0, 0.0)

    # ================= ADJUST FORWARD (pulsed creep) =================
    if ph == 'adjf':
        _track(mem, None, t, x, y, cyaw)
        if not have:
            go('search')
            return _emit(mem, 0.0, 0.0, 0.45)
        if (fl <= f <= fh) or f < fl or mem.get('pf_cnt', 0) >= 5 or el > 10.0:
            go('settle')
            return _emit(mem, 0.0, 0.0, 0.0)
        need = f - KICK_F
        vxc, wzc = _pf(mem, x, y, need)
        return _emit(mem, vxc, wzc, 0.0)

    # ================= ADJUST ROTATION (pulsed, in place) =================
    if ph == 'adjr':
        _track(mem, None, t, x, y, cyaw)
        if not have:
            go('search')
            return _emit(mem, 0.0, 0.0, 0.45)
        s = mem['foot'] if mem['foot'] != 0 else 1
        lat = l * s
        if (ll <= lat <= lh) or mem.get('pt_cnt', 0) >= 5 or el > 11.0:
            go('settle')
            return _emit(mem, 0.0, 0.0, 0.0)
        th = _c((l - s * KICK_L) / max(f, 0.05), -1.0, 1.0)
        vxc, wzc = _pt(mem, cyaw, th)
        return _emit(mem, 0.0, wzc, 0.0)

    # ================= KICK =================
    if ph == 'kick':
        _track(mem, None, t, x, y, cyaw)
        if mem['kick_seen']:
            go('assess')
            return _emit(mem, 0.0, 0.0, 0.35)
        if el > 3.0:
            mem['foot'] = mem['foot'] if mem['foot'] != 0 else 1
            go('settle')
            return _emit(mem, 0.0, 0.0, 0.0)
        mem['pvx'] = 0.0
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0,
                'kick': 'left' if mem['foot'] > 0 else 'right'}

    # ================= ASSESS =================
    if ph == 'assess':
        _track(mem, None, t, x, y, cyaw)
        if el < 2.5:
            return _emit(mem, 0.0, 0.0, 0.42)
        pb = mem.get('pre')
        bw = mem.get('ball_w')
        if pb is not None and bw is not None and (t - mem.get('ball_w_t', -99.0)) < 1.5:
            disp = math.hypot(bw[0] - pb[0], bw[1] - pb[1])
            if disp >= 0.33:
                go('done')
                return _emit(mem, 0.0, 0.0, 0.30)
            mem['foot'] = 0
            mem['adjr_n'] = 0
            mem['adjf_n'] = 0
            mem['settles'] = 0
            go('go')
            return _emit(mem, 0.0, 0.0, _head_for(d))
        if el > 12.0:
            mem['smode'] = 'fast'
            mem['srev'] = cyaw
            mem['foot'] = 0
            go('search')
            return _emit(mem, 0.0, 0.0, 0.45)
        # look around for the ball
        head = 0.38 if int(el / 1.6) % 2 == 0 else 0.56
        vxc, wzc = _turn_cmd(mem, mem['spin'])
        return _emit(mem, vxc, wzc, head)

    return _emit(mem, 0.0, 0.0, 0.30)
