import math


def _c(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _db(v, mn, mx):
    """clamp magnitude into [mn, mx], keep sign (walk ignores tiny commands)."""
    if abs(v) < 1e-9:
        return 0.0
    s = 1.0 if v > 0 else -1.0
    m = abs(v)
    if m < mn:
        m = mn
    if m > mx:
        m = mx
    return s * m


# --- geometry targets for the kick -----------------------------------------
# ball must end up ~0.06-0.10 m forward and a bit to the side of the kick foot
F_TGT = 0.082
F_LO, F_HI = 0.050, 0.112
L_TGT = 0.050          # signed by chosen foot (+ = left foot)
L_LO, L_HI = 0.018, 0.092


def act(obs, mem):
    t = obs.get('time_s')
    if t is None:
        t = 0.0

    if 'state' not in mem:
        mem['state'] = 'search'
        mem['t_start'] = t
        mem['tick'] = 0
        mem['st_tick'] = 0
        mem['head'] = 0.40
        mem['side'] = None
        mem['adj'] = 0
        mem['attempts'] = 0
        mem['spin'] = 1.0
        mem['pulse'] = None
        mem['pre'] = None
        mem['kick_t'] = -99.0

    mem['tick'] += 1
    mem['st_tick'] += 1
    elapsed = t - mem['t_start']

    bf = obs.get('ball_forward_m')
    bl = obs.get('ball_left_m')
    age = obs.get('ball_age_s')
    vis = bool(obs.get('ball_visible'))
    bspd = obs.get('ball_speed_mps')
    if age is None:
        age = 99.0
    have = (bf is not None and bl is not None)
    dist = math.hypot(bf, bl) if have else None
    bearing = math.atan2(bl, bf) if have else 0.0

    def out(vx, wz, head_t, kick=None):
        h = mem['head']
        h = h + _c(head_t - h, -0.22, 0.22)
        h = _c(h, 0.0, 0.6)
        mem['head'] = h
        return {'vx': _c(vx, -0.3, 0.3),
                'wz': _c(wz, -1.5, 1.5),
                'head_down': h,
                'kick': kick}

    def go(s):
        if s == 'search':
            mem['spin'] = 1.0 if (not have or bl >= 0.0) else -1.0
        mem['state'] = s
        mem['st_tick'] = 0

    def world_ball():
        yaw = obs.get('yaw_rad') or 0.0
        x = obs.get('x_m') or 0.0
        y = obs.get('y_m') or 0.0
        return (x + bf * math.cos(yaw) - bl * math.sin(yaw),
                y + bf * math.sin(yaw) + bl * math.cos(yaw))

    def moved_enough():
        if mem['pre'] is None or not have or age > 2.0:
            return False
        wx, wy = world_ball()
        return math.hypot(wx - mem['pre'][0], wy - mem['pre'][1]) >= 0.27

    def head_for(d):
        return _c(math.atan2(0.20, max(d, 0.06)) + 0.06, 0.15, 0.6)

    state = mem['state']

    # ---- robot is kicking: commands ignored, just hold still ---------------
    if obs.get('kicking'):
        if state != 'kick_wait':
            go('kick_wait')
        return out(0.0, 0.0, 0.0)

    # ---- already succeeded -------------------------------------------------
    if state == 'done':
        return out(0.0, 0.0, 0.15)

    # =======================================================================
    if state == 'search':
        if have and (vis or age < 1.0):
            if moved_enough():
                go('done')
                return out(0.0, 0.0, 0.15)
            go('approach')
            return out(0.0, 0.0, head_for(dist))
        # occasional reposition if spinning in place never finds it
        k = mem['st_tick']
        if k > 100 and (k % 70) < 10:
            return out(0.22, 0.0, 0.45)
        phase = (k // 48) % 3
        head_t = (0.45, 0.60, 0.30)[phase]
        return out(0.0, mem['spin'] * 0.7, head_t)

    # =======================================================================
    if state == 'approach':
        if not have:
            go('search')
            return out(0.0, 0.0, 0.45)
        if moved_enough():
            go('done')
            return out(0.0, 0.0, 0.15)
        if age > 5.0 and dist > 0.30:
            go('search')
            return out(0.0, 0.0, 0.45)
        if dist <= 0.32:
            mem['side'] = None
            go('align')
            return out(0.0, 0.0, head_for(dist))

        head_t = head_for(dist)
        if age > 1.2:
            head_t = _c(head_t + 0.12 * math.sin(mem['tick'] * 0.5), 0.10, 0.6)

        if abs(bearing) > 0.30:
            return out(0.0, _db(2.0 * bearing, 0.45, 1.2), head_t)
        vx = 0.30 if dist > 0.55 else 0.22
        wz = _c(1.8 * bearing, -0.6, 0.6)
        if abs(wz) < 0.10:
            wz = 0.0
        return out(vx, wz, head_t)

    # =======================================================================
    if state == 'align':
        if not have:
            go('search')
            return out(0.0, 0.0, 0.45)
        if bspd is not None and bspd > 0.18:
            mem['side'] = None
            go('approach')
            return out(0.0, 0.0, 0.45)
        if mem['side'] is None:
            mem['side'] = 'left' if bl >= 0.0 else 'right'
        sgn = 1.0 if mem['side'] == 'left' else -1.0
        tl = L_TGT * sgn

        if bf <= 0.135:
            go('settle')
            return out(0.0, 0.0, 0.0)
        if dist > 0.42:          # drifted away again
            go('approach')
            return out(0.0, 0.0, head_for(dist))

        err = bl - tl            # wz>0 (left turn) makes bl smaller
        wz = _db(3.0 * err, 0.30, 0.60) if abs(err) > 0.015 else 0.0
        vx = 0.15 if bf > 0.20 else 0.12
        if abs(err) > 0.08 and bf < 0.24:
            vx = 0.0             # turn in place first, then close in
        return out(vx, wz, head_for(dist))

    # =======================================================================
    if state == 'settle':
        if mem['st_tick'] >= 7 and mem['head'] <= 0.02:
            go('adjust')
        return out(0.0, 0.0, 0.0)

    # =======================================================================
    if state == 'adjust':
        if not have:
            go('search')
            return out(0.0, 0.0, 0.45)
        if bspd is not None and bspd > 0.18:
            mem['side'] = None
            mem['adj'] = 0
            go('approach')
            return out(0.0, 0.0, 0.45)
        if dist > 0.30:
            mem['side'] = None
            mem['adj'] = 0
            go('approach')
            return out(0.0, 0.0, head_for(dist))
        if mem['side'] is None:
            mem['side'] = 'left' if bl >= 0.0 else 'right'
        sgn = 1.0 if mem['side'] == 'left' else -1.0

        # ball ended up on the other side -> switch feet instead of shuffling
        if bl * sgn < -0.005 and mem['adj'] < 9:
            mem['side'] = 'right' if mem['side'] == 'left' else 'left'
            sgn = -sgn
        lat = bl * sgn

        ok_f = (F_LO <= bf <= F_HI)
        ok_l = (L_LO <= lat <= L_HI)

        if (ok_f and ok_l) or mem['adj'] >= 12 or elapsed > 52.0:
            if bl >= 0.0:
                mem['side'] = 'left'
            elif bl < 0.0 and not (ok_f and ok_l):
                mem['side'] = 'right'
            mem['pre'] = world_ball()
            mem['kick_t'] = t
            go('kick_wait')
            return out(0.0, 0.0, 0.0, mem['side'])

        mem['adj'] += 1
        if not ok_f:
            step = F_TGT - bf                      # metres, + = forward
            mem['pulse'] = {'n': 2,
                            'vx': _db(step / 0.4, 0.11, 0.20),
                            'wz': 0.0}
        else:
            delta = L_TGT * sgn - bl               # wanted change in bl
            theta = -delta / max(bf, 0.05)         # left turn lowers bl
            mem['pulse'] = {'n': 2,
                            'vx': 0.0,
                            'wz': _db(theta / 0.4, 0.30, 0.80)}
        go('pulse')
        return out(0.0, 0.0, 0.0)

    # =======================================================================
    if state == 'pulse':
        p = mem['pulse'] or {'n': 0, 'vx': 0.0, 'wz': 0.0}
        if mem['st_tick'] <= p['n']:
            return out(p['vx'], p['wz'], 0.0)
        if mem['st_tick'] >= p['n'] + 5:
            go('adjust')
        return out(0.0, 0.0, 0.0)

    # =======================================================================
    if state == 'kick_wait':
        if t - mem['kick_t'] >= 3.0:
            mem['side'] = None
            mem['adj'] = 0
            go('post')
        return out(0.0, 0.0, 0.0)

    # =======================================================================
    if state == 'post':
        # back off so the beak stops hiding the ball, then judge the result
        if mem['st_tick'] <= 8:
            return out(-0.18, 0.0, 0.45)
        if mem['st_tick'] <= 20:
            return out(0.0, 0.0, 0.45)
        if moved_enough() or mem['attempts'] >= 3 or elapsed > 54.0:
            go('done')
            return out(0.0, 0.0, 0.15)
        if have and age < 2.0:
            mem['attempts'] += 1
            go('approach')
        else:
            mem['attempts'] += 1
            go('search')
        return out(0.0, 0.0, 0.45)

    # fallback
    go('search')
    return out(0.0, 0.0, 0.45)
