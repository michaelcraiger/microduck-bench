import math


def _c(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _wrap(a):
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


# Stand-off targets in TRUNK frame (forward, |lateral|), tried in order.
# The kick box is quoted relative to the kicking FOOT, so the trunk-frame
# numbers are uncertain; retries sweep the plausible range.
TGT = ((0.135, 0.070), (0.175, 0.085), (0.105, 0.055), (0.155, 0.100))

WT = 1.40      # this gait only really turns near the top of the wz range
VMAX = 0.26


def act(obs, mem):
    # ------------------------------------------------ unpack
    t = obs.get('time_s')
    t = 0.0 if t is None else float(t)
    x = obs.get('x_m')
    x = 0.0 if x is None else float(x)
    y = obs.get('y_m')
    y = 0.0 if y is None else float(y)
    yaw = obs.get('yaw_rad')
    yaw = 0.0 if yaw is None else float(yaw)

    if 'init' not in mem:
        mem['init'] = True
        mem['state'] = 'search'
        mem['t_state'] = t
        mem['t_prev'] = t
        mem['x_prev'] = x
        mem['y_prev'] = y
        mem['yaw_prev'] = yaw
        mem['rate'] = 0.0
        mem['still'] = 0.0
        mem['swept'] = 0.0
        mem['vx_prev'] = 0.0
        mem['wz_prev'] = 0.0
        mem['hd_prev'] = 0.30
        mem['spin'] = 1.0
        mem['side'] = 1.0
        mem['att'] = 0
        mem['kicks'] = 0
        mem['judge'] = False
        mem['done'] = False
        mem['rec_end'] = -1.0
        mem['search_t0'] = t
        mem['walk_end'] = -1.0
        mem['t_kick'] = -99.0

    # ------------------------------------------------ odometry / stall watch
    dt = t - mem['t_prev']
    if dt <= 1e-3 or dt > 1.5:
        dt = 0.2
    dx = x - mem['x_prev']
    dy = y - mem['y_prev']
    dyaw = _wrap(yaw - mem['yaw_prev'])
    mem['t_prev'] = t
    mem['x_prev'] = x
    mem['y_prev'] = y
    mem['yaw_prev'] = yaw
    mem['rate'] = 0.55 * mem['rate'] + 0.45 * (dyaw / dt)
    mem['swept'] += abs(dyaw)

    disp = math.hypot(dx, dy)
    moved = (disp > 0.006) or (abs(dyaw) > 0.025)
    cmd_move = (abs(mem['vx_prev']) >= 0.10) or (abs(mem['wz_prev']) >= 1.0)
    if cmd_move and not moved:
        mem['still'] += dt
    elif moved:
        mem['still'] = 0.0
    frozen = (mem['still'] >= 1.6)

    # ------------------------------------------------ command shaping
    def out(vx, wz, hd, kick=None):
        # forward: tiny commands do nothing, backward barely works at all
        if vx > 0.05:
            vx = _c(vx, 0.11, VMAX)
        elif vx < -0.05:
            vx = -0.16
        else:
            vx = 0.0
        pv = mem['vx_prev']
        if vx > pv + 0.13:
            vx = pv + 0.13
        # turn: bang-bang.  Measured: |wz| <= 1.0 produces ~no rotation,
        # |wz| ~ 1.4 with vx ~ 0.12 gives ~0.6 rad/s.
        if wz > 0.12:
            wz = WT
        elif wz < -0.12:
            wz = -WT
        else:
            wz = 0.0
        hd = _c(hd, 0.0, 0.6)
        ph = mem['hd_prev']
        if hd > ph + 0.22:
            hd = ph + 0.22
        elif hd < ph - 0.30:
            hd = ph - 0.30
        mem['vx_prev'] = vx
        mem['wz_prev'] = wz
        mem['hd_prev'] = hd
        return {'vx': float(vx), 'wz': float(wz),
                'head_down': float(hd), 'kick': kick}

    def go(s):
        if mem['state'] != s:
            mem['state'] = s
            mem['t_state'] = t
            mem['still'] = 0.0
        return s

    # ------------------------------------------------ kick in progress
    if obs.get('kicking'):
        mem['vx_prev'] = 0.0
        mem['wz_prev'] = 0.0
        mem['hd_prev'] = 0.0
        mem['still'] = 0.0
        mem['state'] = 'post'
        mem['t_state'] = t
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    # ------------------------------------------------ ball info
    bfo = obs.get('ball_forward_m')
    blo = obs.get('ball_left_m')
    age = obs.get('ball_age_s')
    if age is None:
        age = 99.0
    have = (bfo is not None) and (blo is not None)
    if have:
        bf = float(bfo)
        bl = float(blo)
        d = math.hypot(bf, bl)
    else:
        bf = 0.0
        bl = 0.0
        d = 99.0
    fresh = have and (age < 0.8)

    bft, blt_mag = TGT[mem['att'] % len(TGT)]
    bl_tgt = blt_mag * mem['side']

    # turning left (+wz) decreases ball_left; damp with the measured yaw rate
    def steer(err, bfe):
        bfe = max(bfe, 0.12)
        pred = err - mem['rate'] * 0.45 * bfe
        dth = pred / bfe
        if dth > 0.085:
            return 1.0
        if dth < -0.085:
            return -1.0
        return 0.0

    # ------------------------------------------------ believed success: stand
    if mem['done']:
        return out(0.0, 0.0, 0.15)

    # ------------------------------------------------ recovery from a stall
    if t < mem['rec_end']:
        if (mem['rec_end'] - t) > 1.6:
            return out(0.0, 0.0, 0.25)
        return out(0.15, WT * mem['spin'], 0.38)

    if frozen:
        mem['still'] = 0.0
        if have and age < 6.0 and 0.05 < bf < 0.30 and \
                mem['state'] in ('approach', 'close'):
            # wedged against the ball: that is already a kicking position
            go('settle')
        else:
            mem['rec_end'] = t + 2.6
            mem['search_t0'] = t
            mem['swept'] = 0.0
            go('search')
            return out(0.0, 0.0, 0.25)

    st = mem['state']

    # last-chance kick if the clock is nearly out and we never tried
    if t > 53.0 and mem['kicks'] == 0 and have and age < 6.0 and bf < 0.34 \
            and st not in ('settle', 'post'):
        st = go('settle')

    el = t - mem['t_state']

    # ------------------------------------------------ post kick
    if st == 'post':
        if el < 1.0:
            return out(0.0, 0.0, 0.30)
        mem['kicks'] += 1
        mem['att'] += 1
        mem['judge'] = True
        mem['search_t0'] = t
        mem['swept'] = 0.0
        mem['walk_end'] = -1.0
        st = go('search')
        el = 0.0

    # ------------------------------------------------ search
    if st == 'search':
        if have and age < 1.5 and 0.04 < d < 1.8:
            if mem['judge']:
                if fresh:
                    mem['judge'] = False
                    if d >= 0.52 or t > 46.0:
                        mem['done'] = True
                        return out(0.0, 0.0, 0.15)
                    mem['side'] = 1.0 if bl >= 0.0 else -1.0
                    st = go('approach')
                    el = 0.0
            else:
                if d < 0.60:
                    mem['side'] = 1.0 if bl >= 0.0 else -1.0
                st = go('close' if bf < 0.26 else 'approach')
                el = 0.0
        if st == 'search':
            # give up on a kicked ball we cannot re-find
            if mem['judge'] and (t - mem['t_state']) > 11.0:
                mem['done'] = True
                return out(0.0, 0.0, 0.15)
            if t < mem['walk_end']:
                return out(0.22, 0.0, 0.40)
            if mem['swept'] > 13.5:
                mem['swept'] = 0.0
                mem['walk_end'] = t + 2.5
                mem['spin'] = -mem['spin']
                return out(0.18, 0.0, 0.40)
            hd = 0.40 if (int(mem['swept'] / 6.3) % 2 == 0) else 0.52
            return out(0.12, WT * mem['spin'], hd)

    # ------------------------------------------------ approach
    if st == 'approach':
        if (not have) or age > 4.0:
            mem['search_t0'] = t
            mem['swept'] = 0.0
            st = go('search')
            return out(0.12, WT * mem['spin'], 0.42)
        if el > 20.0:
            mem['rec_end'] = t + 2.6
            mem['swept'] = 0.0
            go('search')
            return out(0.0, 0.0, 0.25)
        if bf < 0.26:
            st = go('close')
            el = 0.0
        else:
            hd = _c(math.atan2(0.20, max(d, 0.14)), 0.18, 0.55)
            brg = math.atan2(bl, max(bf, 0.08))
            if abs(brg) > 0.50:
                mem['spin'] = 1.0 if bl > 0.0 else -1.0
                return out(0.11, 1.0 if bl > 0.0 else -1.0, hd)
            w = steer(bl - bl_tgt, bf)
            if d > 0.60:
                vx = 0.24
            elif d > 0.40:
                vx = 0.17
            else:
                vx = 0.13
            if w != 0.0 and d < 0.50:
                vx = 0.12
            return out(vx, w, hd)

    # ------------------------------------------------ close: final line-up
    if st == 'close':
        if (not have) or age > 8.0:
            mem['search_t0'] = t
            mem['swept'] = 0.0
            st = go('search')
            return out(0.12, WT * mem['spin'], 0.42)
        if bf > 0.36:
            st = go('approach')
            return out(0.13, 0.0, 0.50)
        if el > 9.0:
            st = go('settle')
            el = 0.0
        else:
            hd = 0.56 if bf > 0.205 else 0.0
            if bf <= bft + 0.012:
                st = go('settle')
                el = 0.0
            else:
                w = steer(bl - bl_tgt, bf) if bf > 0.195 else 0.0
                vx = 0.12
                return out(vx, w, hd)

    # ------------------------------------------------ settle, then kick
    if st == 'settle':
        hdn = obs.get('head_down')
        hdn = 0.0 if hdn is None else float(hdn)
        ready = (hdn <= 0.09 and mem['hd_prev'] <= 0.02)
        if el >= 1.2 and (ready or el > 2.8):
            if have and bl > 0.015:
                foot = 'left'
            elif have and bl < -0.015:
                foot = 'right'
            else:
                foot = 'left' if mem['side'] > 0 else 'right'
            mem['t_kick'] = t
            mem['vx_prev'] = 0.0
            mem['wz_prev'] = 0.0
            mem['hd_prev'] = 0.0
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': foot}
        if el > 4.5:
            mem['att'] += 1
            st = go('close')
            return out(0.0, 0.0, 0.50)
        return out(0.0, 0.0, 0.0)

    # ------------------------------------------------ fallback
    mem['swept'] = 0.0
    go('search')
    return out(0.12, WT * mem['spin'], 0.42)
