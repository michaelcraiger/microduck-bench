import math


def _c(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _wrap(a):
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


def _sg(v):
    return 1.0 if v >= 0.0 else -1.0


# (forward stand-off target, lateral offset magnitude) tried in turn.
# The kick box is quoted relative to the FOOT, so the trunk-frame numbers are
# uncertain; cycle through plausible ones instead of betting on one.
ATT = ((0.165, 0.045), (0.135, 0.075), (0.200, 0.030),
       (0.115, 0.055), (0.165, 0.090), (0.145, 0.040))


def act(obs, mem):
    t = obs.get('time_s')
    t = 0.0 if t is None else float(t)
    x = obs.get('x_m')
    x = 0.0 if x is None else float(x)
    y = obs.get('y_m')
    y = 0.0 if y is None else float(y)
    yaw = obs.get('yaw_rad')
    yaw = 0.0 if yaw is None else float(yaw)

    # ------------------------------------------------ init
    if 'init' not in mem:
        mem['init'] = True
        mem['state'] = 'find'
        mem['t_state'] = t
        mem['t_prev'] = t
        mem['yaw_prev'] = yaw
        mem['x_prev'] = x
        mem['y_prev'] = y
        mem['rate_f'] = 0.0
        mem['spd_f'] = 0.0
        mem['bx'] = None
        mem['by'] = None
        mem['t_ball'] = -99.0
        mem['rej'] = 0
        mem['foot'] = None
        mem['att'] = 0
        mem['kicks'] = 0
        mem['spin'] = 1.0
        mem['stall'] = 0
        mem['cmd_vx'] = 0.0
        mem['cmd_wz'] = 0.0
        mem['turn_tgt'] = None
        mem['turn_t0'] = t
        mem['turned'] = 0.0

    # ------------------------------------------------ odometry
    dt = t - mem['t_prev']
    if dt <= 1e-3 or dt > 2.0:
        dt = 0.2
    dyaw = _wrap(yaw - mem['yaw_prev'])
    ddx = x - mem['x_prev']
    ddy = y - mem['y_prev']
    mem['t_prev'] = t
    mem['yaw_prev'] = yaw
    mem['x_prev'] = x
    mem['y_prev'] = y
    mem['rate_f'] = 0.5 * mem['rate_f'] + 0.5 * (dyaw / dt)
    inst_spd = math.hypot(ddx, ddy) / dt
    mem['spd_f'] = 0.5 * mem['spd_f'] + 0.5 * inst_spd
    mem['turned'] += abs(dyaw)

    # stall / contact detection (walking commanded but no ground speed)
    if mem['cmd_vx'] >= 0.09:
        if inst_spd < 0.05:
            mem['stall'] += 1
        else:
            mem['stall'] = max(0, mem['stall'] - 2)
    else:
        mem['stall'] = 0

    # ------------------------------------------------ kick running
    if obs.get('kicking'):
        mem['cmd_vx'] = 0.0
        mem['cmd_wz'] = 0.0
        mem['state'] = 'post'
        mem['t_state'] = t
        mem['turn_tgt'] = None
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    # ------------------------------------------------ ball bookkeeping
    bsp = obs.get('ball_speed_mps')
    moving = (bsp is not None and bsp > 0.12)
    age_o = obs.get('ball_age_s')
    bfo = obs.get('ball_forward_m')
    blo = obs.get('ball_left_m')

    if bfo is not None and blo is not None and age_o is not None and age_o <= 0.5:
        do = math.hypot(bfo, blo)
        lim = 1.15 if mem['kicks'] == 0 else 2.2
        if 0.03 <= do <= lim:
            cy, sy = math.cos(yaw), math.sin(yaw)
            wx = x + cy * bfo - sy * blo
            wy = y + sy * bfo + cy * blo
            ok = True
            if (mem['bx'] is not None and (t - mem['t_ball']) < 3.0
                    and not moving and mem['rej'] < 3):
                if math.hypot(wx - mem['bx'], wy - mem['by']) > 0.40:
                    ok = False
                    mem['rej'] += 1
            if ok:
                mem['rej'] = 0
                if mem['bx'] is None or (t - mem['t_ball']) > 1.0 or moving:
                    mem['bx'], mem['by'] = wx, wy
                else:
                    mem['bx'] = 0.5 * mem['bx'] + 0.5 * wx
                    mem['by'] = 0.5 * mem['by'] + 0.5 * wy
                mem['t_ball'] = t

    have = mem['bx'] is not None
    if have:
        cy, sy = math.cos(yaw), math.sin(yaw)
        rx = mem['bx'] - x
        ry = mem['by'] - y
        bf = cy * rx + sy * ry
        bl = -sy * rx + cy * ry
        dist = math.hypot(bf, bl)
        bage = t - mem['t_ball']
    else:
        bf = bl = 0.0
        dist = 9.0
        bage = 99.0

    # ------------------------------------------------ helpers
    def out(vx, wz, hd, kick=None):
        vx = _c(vx, -0.26, 0.28)
        if abs(vx) < 0.05:
            vx = 0.0
        elif abs(vx) < 0.10:
            vx = 0.10 * _sg(vx)
        wz = _c(wz, -1.45, 1.45)
        if abs(wz) < 0.22:
            wz = 0.0
        elif abs(wz) < 0.80:
            wz = 0.80 * _sg(wz)
        if abs(vx) > 0.18 and abs(wz) > 1.0:
            wz = 1.0 * _sg(wz)
        if vx < -0.02 and abs(wz) > 0.9:
            wz = 0.9 * _sg(wz)
        pv = mem['cmd_vx']
        if vx > pv + 0.14:
            vx = pv + 0.14
        mem['cmd_vx'] = vx
        mem['cmd_wz'] = wz
        return {'vx': float(vx), 'wz': float(wz),
                'head_down': float(_c(hd, 0.0, 0.6)), 'kick': kick}

    def turn_cmd(tgt):
        """Closed-loop yaw step; returns 0.0 when the turn is finished."""
        rem = _wrap(tgt - yaw)
        eff = rem - mem['rate_f'] * 0.30
        if abs(rem) < 0.05 or abs(eff) < 0.07:
            return 0.0
        return _c(eff * 4.0, -1.35, 1.35)

    def go(s):
        if mem['state'] != s:
            mem['state'] = s
            mem['t_state'] = t
            mem['turn_tgt'] = None

    st = mem['state']
    el = t - mem['t_state']

    # watchdog: never get locked in a state (killed the previous version)
    if el > 14.0 and st not in ('find',):
        mem['foot'] = None
        mem['turned'] = 0.0
        go('find')
        st = 'find'
        el = 0.0

    # ------------------------------------------------ post kick
    if st == 'post':
        if el < 0.8:
            return out(0.0, 0.0, 0.0)
        mem['kicks'] += 1
        mem['att'] += 1
        mem['foot'] = None
        go('backoff')
        st = 'backoff'
        el = 0.0

    if st == 'backoff':
        if el < 1.0:
            return out(-0.18, 0.0, 0.42)
        if moving and el < 3.0:
            return out(0.0, 0.0, 0.42)
        mem['turned'] = 0.0
        mem['foot'] = None
        if have and bage < 6.0 and dist < 1.0:
            go('approach')
            st = 'approach'
            el = 0.0
        else:
            go('find')
            st = 'find'
            el = 0.0

    # ------------------------------------------------ widen (ball too near to see)
    if st == 'widen':
        if el < 1.6 and not (have and bage < 1.0):
            return out(-0.20, 0.0, 0.30)
        mem['turned'] = 0.0
        go('find')
        st = 'find'
        el = 0.0

    # ------------------------------------------------ find: spin, hold head steady
    if st == 'find':
        if have and bage < 1.5 and dist < 1.2:
            mem['foot'] = None
            go('approach')
            st = 'approach'
            el = 0.0
        else:
            tilts = (0.42, 0.28, 0.56)
            hd = tilts[int(mem['turned'] / 4.2) % 3]
            if mem['turned'] > 8.5:
                mem['turned'] = 0.0
                go('widen')
                return out(-0.20, 0.0, 0.30)
            return out(0.10, 1.45 * mem['spin'], hd)

    bft, blm = ATT[mem['att'] % len(ATT)]

    # ------------------------------------------------ approach
    if st == 'approach':
        if (not have) or bage > 6.0:
            mem['turned'] = 0.0
            go('find')
            return out(0.10, 1.45 * mem['spin'], 0.42)
        hd = _c(math.atan2(0.21, max(dist, 0.14)), 0.15, 0.56)
        if moving and dist > 0.25:
            return out(0.0, 0.0, hd)
        if mem['foot'] is None and dist < 0.60:
            mem['foot'] = 'left' if bl >= 0.0 else 'right'
        if dist <= 0.31:
            go('align')
            st = 'align'
            el = 0.0
        else:
            if mem['foot'] is None:
                blt = 0.0
            else:
                blt = blm * (1.0 if mem['foot'] == 'left' else -1.0)
            berr = math.atan2(bl - blt, max(bf, 0.08))
            if abs(berr) > 0.35:
                return out(0.0, _c(3.0 * berr, -1.4, 1.4), hd)
            if abs(berr) > 0.12:
                return out(0.15, _c(3.0 * berr, -1.1, 1.1), hd)
            return out(0.26 if dist > 0.55 else 0.16, 0.0, hd)

    # ------------------------------------------------ align: offset, then creep
    if st == 'align':
        if not have:
            mem['turned'] = 0.0
            go('find')
            return out(0.10, 1.45 * mem['spin'], 0.42)
        if mem['foot'] is None:
            mem['foot'] = 'left' if bl >= 0.0 else 'right'
        s = 1.0 if mem['foot'] == 'left' else -1.0
        blt = blm * s
        hd = 0.56 if dist < 0.26 else 0.48

        if moving and el > 0.6:
            mem['foot'] = None
            go('backoff')
            return out(0.0, 0.0, 0.42)
        if bf < 0.05:
            mem['foot'] = None
            go('backoff')
            return out(-0.16, 0.0, 0.45)
        if dist > 0.44:
            mem['foot'] = None
            go('approach')
            return out(0.12, 0.0, hd)

        forced = (el > 8.5) or (t > 50.0 and mem['kicks'] == 0)
        lat_tol = 0.050 if forced else 0.020

        # finish any turn burst in progress
        if mem['turn_tgt'] is not None:
            if t - mem['turn_t0'] > 2.5:
                mem['turn_tgt'] = None
            else:
                wz = turn_cmd(mem['turn_tgt'])
                if wz == 0.0:
                    mem['turn_tgt'] = None
                else:
                    return out(0.0, wz, hd)

        err = bl - blt
        contact = (mem['stall'] >= 4)
        if abs(err) > lat_tol and bf > 0.085 and not contact:
            # turning left reduces ball_left: dyaw = err / bf
            mem['turn_tgt'] = yaw + _c(err / max(bf, 0.10), -0.55, 0.55)
            mem['turn_t0'] = t
            return out(0.0, turn_cmd(mem['turn_tgt']), hd)

        if bf <= bft or contact or forced:
            go('settle')
            st = 'settle'
            el = 0.0
        else:
            return out(0.12, 0.0, hd)

    # ------------------------------------------------ settle: level head, stop, kick
    if st == 'settle':
        foot = mem.get('foot') or 'left'
        if have:
            if bl > 0.015:
                foot = 'left'
            elif bl < -0.015:
                foot = 'right'
        hdn = obs.get('head_down')
        hdn = 0.0 if hdn is None else hdn
        ready = (hdn <= 0.09)
        stopped = (mem['spd_f'] < 0.06)
        if el >= 1.0 and (ready or el > 2.6) and (stopped or el > 3.2):
            mem['cmd_vx'] = 0.0
            mem['cmd_wz'] = 0.0
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': foot}
        if el > 4.5:
            go('align')
            return out(0.0, 0.0, 0.5)
        return out(0.0, 0.0, 0.0)

    # ------------------------------------------------ fallback
    mem['turned'] = 0.0
    go('find')
    return out(0.10, 1.45 * mem['spin'], 0.42)
