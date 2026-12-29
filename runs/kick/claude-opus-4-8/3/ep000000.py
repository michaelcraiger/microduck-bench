import math


def _clip(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def act(obs, mem):
    t = obs['time_s']
    mem.setdefault('phase', 'search')
    mem.setdefault('foot', None)
    mem.setdefault('sdir', 1.0)

    bf = obs['ball_forward_m']
    bl = obs['ball_left_m']
    vis = obs['ball_visible']
    age = obs['ball_age_s']
    have = bf is not None
    spd = obs.get('ball_speed_mps') or 0.0
    hd = obs.get('head_down', 0.0)

    dist = math.hypot(bf, bl) if have else None
    bearing = math.atan2(bl, bf) if have else None

    out = {'vx': 0.0, 'wz': 0.0, 'head_down': 0.35, 'kick': None}

    # While a kick executes, commands are ignored.
    if obs.get('kicking'):
        return out

    fresh = (age is not None and age < 0.8)

    # ---------------- transitions ----------------
    ph = mem['phase']

    if ph == 'search':
        if vis and fresh:
            # remember which way the ball sits for later searches
            mem['sdir'] = 1.0 if (bearing is None or bearing >= 0) else -1.0
            mem['phase'] = 'approach'

    elif ph == 'approach':
        if not have or (age is not None and age > 3.0):
            mem['phase'] = 'search'
        elif dist is not None and dist < 0.19:
            mem['foot'] = 'left' if bl >= 0 else 'right'
            mem['phase'] = 'align'

    elif ph == 'align':
        if not have or (age is not None and age > 3.5):
            mem['phase'] = 'search'
        elif dist is not None and dist > 0.30:
            mem['phase'] = 'approach'
        else:
            foot = mem['foot']
            ok_f = 0.058 <= bf <= 0.10
            if foot == 'left':
                ok_l = 0.022 <= bl <= 0.065
            else:
                ok_l = -0.065 <= bl <= -0.022
            if ok_f and ok_l:
                mem['phase'] = 'settle'
                mem['settle_t'] = t

    elif ph == 'settle':
        if t - mem.get('settle_t', t) > 0.8 and hd <= 0.09:
            mem['phase'] = 'do_kick'
        elif t - mem.get('settle_t', t) > 3.5:
            mem['phase'] = 'do_kick'  # give up waiting, kick anyway

    elif ph == 'wait_kick':
        if t - mem.get('kick_t', t) > 0.6 and not obs.get('kicking'):
            mem['phase'] = 'verify'
            mem['verify_t'] = t

    elif ph == 'verify':
        pre = mem.get('pre_dist', 0.0)
        moved = (dist is not None and dist > pre + 0.05) or spd > 0.1
        if moved:
            mem['phase'] = 'done'
        elif t - mem.get('verify_t', t) > 1.5:
            mem['foot'] = None
            mem['phase'] = 'search'

    ph = mem['phase']

    # ---------------- actions ----------------
    if ph == 'search':
        out['head_down'] = _clip(0.45 + 0.12 * math.sin(t * 1.4), 0.25, 0.58)
        if have and (age is not None and age < 2.0) and bearing is not None:
            w = _clip(2.0 * bearing, -1.0, 1.0)
            if 0.0 < abs(w) < 0.4:
                w = 0.4 * (1 if w > 0 else -1)
            out['wz'] = w
        else:
            out['wz'] = 0.85 * mem['sdir']

    elif ph == 'approach':
        out['head_down'] = _clip(0.60 - 0.40 * (dist or 0.5), 0.30, 0.55)
        w = _clip(2.5 * bearing, -1.2, 1.2)
        if 0.0 < abs(w) < 0.45:
            w = 0.45 * (1 if w > 0 else -1)
        out['wz'] = w
        if abs(bearing) < 0.35:
            vx = _clip(0.7 * dist, 0.12, 0.3)
            if dist < 0.30:
                vx = min(vx, 0.15)
            out['vx'] = vx
        else:
            out['vx'] = 0.0

    elif ph == 'align':
        out['head_down'] = 0.52
        foot = mem['foot']
        tl = 0.042 if foot == 'left' else -0.042
        # steer so the ball reaches the kicking side (turn right -> ball_left up)
        err_l = tl - bl
        w = _clip(-3.0 * err_l, -0.7, 0.7)
        if 0.0 < abs(w) < 0.35:
            w = 0.35 * (1 if w > 0 else -1)
        out['wz'] = w
        # only creep forward if the ball is still beyond kick reach
        if bf > 0.12:
            vx = _clip(1.0 * (bf - 0.085), 0.08, 0.12)
            if abs(err_l) > 0.05:
                vx *= 0.5
            out['vx'] = vx
        else:
            out['vx'] = 0.0  # within reach: let the kick swing cover it

    elif ph == 'settle':
        out['head_down'] = 0.0
        out['vx'] = 0.0
        out['wz'] = 0.0

    elif ph == 'do_kick':
        out['head_down'] = 0.0
        out['vx'] = 0.0
        out['wz'] = 0.0
        out['kick'] = mem.get('foot') or 'left'
        mem['pre_dist'] = dist if dist is not None else 0.0
        mem['kick_t'] = t
        mem['phase'] = 'wait_kick'

    elif ph == 'wait_kick':
        out['head_down'] = 0.0

    elif ph == 'verify':
        out['head_down'] = 0.3

    else:  # done
        out['head_down'] = 0.3
        out['vx'] = 0.0
        out['wz'] = 0.0

    out['vx'] = _clip(out['vx'], -0.3, 0.3)
    out['wz'] = _clip(out['wz'], -1.5, 1.5)
    out['head_down'] = _clip(out['head_down'], 0.0, 0.6)
    return out
