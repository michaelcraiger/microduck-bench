import math


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _shape(v, vmin, vmax, dead):
    """Gait ignores tiny commands: snap to zero or to a usable magnitude."""
    a = abs(v)
    if a < dead:
        return 0.0
    s = 1.0 if v > 0.0 else -1.0
    if a < vmin:
        a = vmin
    if a > vmax:
        a = vmax
    return s * a


def _slew(target, prev, up, down):
    """Limit command growth (stability); allow quick decay toward zero."""
    if target * prev >= 0.0 and abs(target) <= abs(prev):
        r = down
    else:
        r = up
    if target > prev + r:
        return prev + r
    if target < prev - r:
        return prev - r
    return target


def act(obs, mem):
    t = obs.get('time_s') or 0.0

    if 'state' not in mem:
        mem['state'] = 'search'
        mem['t_state'] = t
        mem['foot'] = None
        mem['vx'] = 0.0
        mem['wz'] = 0.0
        mem['spin'] = 1.0
        mem['t_align'] = t
        mem['settle_tries'] = 0

    def setstate(s):
        if mem['state'] != s:
            mem['state'] = s
            mem['t_state'] = t

    def out(vx, wz, hd, kick=None):
        vx = _shape(vx, 0.085, 0.25, 0.035)
        wz = _shape(wz, 0.33, 1.20, 0.10)
        vx = _slew(vx, mem.get('vx', 0.0), 0.10, 0.30)
        wz = _slew(wz, mem.get('wz', 0.0), 0.50, 1.50)
        # don't walk fast and spin hard at the same time
        if abs(vx) > 0.14 and abs(wz) > 0.75:
            wz = 0.75 if wz > 0 else -0.75
        mem['vx'] = vx
        mem['wz'] = wz
        return {'vx': float(_clamp(vx, -0.3, 0.3)),
                'wz': float(_clamp(wz, -1.5, 1.5)),
                'head_down': float(_clamp(hd, 0.0, 0.6)),
                'kick': kick}

    # ---- kick in progress -------------------------------------------------
    if obs.get('kicking'):
        mem['vx'] = 0.0
        mem['wz'] = 0.0
        mem['state'] = 'post'
        mem['t_state'] = t
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    # ---- ball estimate ----------------------------------------------------
    bf = obs.get('ball_forward_m')
    bl = obs.get('ball_left_m')
    age = obs.get('ball_age_s')
    have = (bf is not None) and (bl is not None)
    if age is None:
        age = 99.0
    bspd = obs.get('ball_speed_mps')
    moving = (bspd is not None and bspd > 0.05)

    st = mem['state']
    if st not in ('search', 'approach', 'align', 'settle', 'backoff', 'post'):
        st = 'search'
        setstate('search')
    el = t - mem['t_state']

    # ---- after a kick: stand, then back away and look again ---------------
    if st == 'post':
        if el < 0.8:
            return out(0.0, 0.0, 0.45)
        mem['foot'] = None
        mem['settle_tries'] = 0
        setstate('backoff')
        el = 0.0
        st = 'backoff'

    # ---- backoff: create room, then re-acquire ----------------------------
    if st == 'backoff':
        if el < 1.8:
            return out(-0.14, 0.0, 0.50)
        mem['foot'] = None
        setstate('search')
        el = 0.0
        st = 'search'

    # ---- search: spin in place, sweeping the head -------------------------
    if st == 'search':
        if have and age < 1.2 and not moving:
            setstate('approach')
            el = 0.0
            st = 'approach'
        else:
            if have and age < 12.0 and abs(bl) > 0.02:
                mem['spin'] = 1.0 if bl > 0.0 else -1.0
            hd = 0.33 + 0.22 * math.sin(2.0 * math.pi * el / 2.2)
            vx = 0.0
            wz = 0.62 * mem['spin']
            if el > 13.0:
                ph = (el - 13.0) % 9.0
                if ph < 2.2:          # step to a new vantage point
                    vx = 0.16
                    wz = 0.0
                    hd = 0.30
            return out(vx, wz, hd)

    # ---- approach: drive to ~0.30 m, ball centred -------------------------
    if st == 'approach':
        if (not have) or age > 6.0 or moving:
            setstate('search')
            return out(0.0, 0.55 * mem['spin'], 0.40)
        d = math.hypot(bf, bl)
        b = math.atan2(bl, bf)
        hd = _clamp(math.atan2(0.19, max(d, 0.10)) + 0.04, 0.15, 0.60)
        if d <= 0.30:
            mem['t_align'] = t
            mem['foot'] = None
            setstate('align')
            el = 0.0
            st = 'align'
        else:
            if abs(b) > 0.55:
                return out(0.0, 1.7 * b, hd)
            if abs(b) > 0.22:
                return out(0.11, 1.5 * b, hd)
            v = 0.25 if d > 0.50 else 0.16
            return out(v, 1.2 * b, hd)

    # ---- align: put the ball beside the chosen foot -----------------------
    if st == 'align':
        if not have:
            setstate('search')
            return out(0.0, 0.55 * mem['spin'], 0.40)
        if moving:
            setstate('search')
            return out(0.0, 0.0, 0.45)
        if age > 9.0 or (t - mem['t_align']) > 14.0 or bf < 0.045:
            setstate('backoff')
            return out(-0.13, 0.0, 0.50)
        if math.hypot(bf, bl) > 0.40:
            setstate('approach')
            return out(0.10, 1.2 * math.atan2(bl, bf), 0.50)

        if mem['foot'] is None:
            mem['foot'] = 'left' if bl >= -0.004 else 'right'
        left = (mem['foot'] == 'left')
        yoff = 0.040 if left else -0.040

        # acceptance window (kick box: 0.06-0.10 fwd, 0.02-0.065 side)
        ok_f = 0.062 <= bf <= 0.099
        ok_l = (0.021 <= bl <= 0.062) if left else (-0.062 <= bl <= -0.021)
        if ok_f and ok_l:
            setstate('settle')
            mem['settle_tries'] = mem.get('settle_tries', 0) + 1
            return out(0.0, 0.0, 0.0)

        desperate = t > 42.0
        lat_tol = 0.030 if desperate else 0.018
        ex = bf - 0.085
        ey = bl - yoff
        look = max(bf, 0.15)
        steer = math.atan2(ey, look)   # +wz (left turn) reduces ball_left

        if bf > 0.165:
            wz = 2.0 * steer
            vx = _clamp(0.9 * ex, 0.0, 0.16)
            if abs(steer) > 0.45:
                vx = 0.0
            elif abs(steer) > 0.22:
                vx = min(vx, 0.09)
        else:
            if abs(ey) > lat_tol:
                wz = _clamp(3.0 * steer, -0.40, 0.40)
                vx = 0.0
            else:
                wz = 0.0
                if ex > 0.010:
                    vx = 0.09
                elif ex < -0.022:
                    vx = -0.09
                else:
                    vx = 0.0
        return out(vx, wz, 0.60)

    # ---- settle: level head, stop, then kick ------------------------------
    if st == 'settle':
        left = (mem.get('foot') == 'left')
        inbox = have and (0.055 <= bf <= 0.105) and \
            ((0.016 <= bl <= 0.068) if left else (-0.068 <= bl <= -0.016))
        if moving and el > 0.8:
            mem['foot'] = None
            setstate('search')
            return out(0.0, 0.0, 0.45)
        forced = (mem.get('settle_tries', 0) >= 3) or (t > 50.0)
        if (not inbox) and (not forced) and el > 1.0:
            mem['t_align'] = t
            setstate('align')
            return out(0.0, 0.0, 0.60)
        hd_now = obs.get('head_down')
        if hd_now is None:
            hd_now = 0.0
        head_ready = (hd_now <= 0.07) or (el > 2.6)
        if el >= 1.2 and head_ready and not moving:
            mem['vx'] = 0.0
            mem['wz'] = 0.0
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0,
                    'kick': mem.get('foot') or 'left'}
        if el > 6.0:
            mem['t_align'] = t
            setstate('align')
            return out(0.0, 0.0, 0.60)
        return out(0.0, 0.0, 0.0)

    # fallback
    setstate('search')
    return out(0.0, 0.55 * mem['spin'], 0.40)
