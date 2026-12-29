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
    fresh = (age is not None and age < 1.0)

    out = {'vx': 0.0, 'wz': 0.0, 'head_down': 0.35, 'kick': None}

    # Commands ignored during a kick swing.
    if obs.get('kicking'):
        out['head_down'] = 0.0
        return out

    TB = 0.42          # target bearing offset so ball lands on the kick side
    STOP_F = 0.13      # trunk-forward dist at which we stop to kick
    ph = mem['phase']

    # ---------------- transitions ----------------
    if ph == 'search':
        if vis and fresh and bearing is not None:
            mem['foot'] = 'left' if bearing >= 0 else 'right'
            mem['sdir'] = 1.0 if bearing >= 0 else -1.0
            mem['phase'] = 'approach'

    elif ph == 'approach':
        if not have or (age is not None and age > 4.0):
            mem['phase'] = 'search'
        elif bf is not None and bf <= STOP_F and (bearing is None or abs(bearing) < 0.9):
            mem['phase'] = 'settle'
            mem['settle_t'] = t
        elif bf is not None and bf <= 0.095:
            mem['phase'] = 'settle'   # very close: commit no matter what
            mem['settle_t'] = t

    elif ph == 'settle':
        # hold still, level head, then kick
        if t - mem.get('settle_t', t) > 1.0 and hd <= 0.08:
            mem['phase'] = 'do_kick'
        elif t - mem.get('settle_t', t) > 3.5:
            mem['phase'] = 'do_kick'

    elif ph == 'wait_kick':
        if t - mem.get('kick_t', t) > 0.8 and not obs.get('kicking'):
            mem['phase'] = 'verify'
            mem['verify_t'] = t

    elif ph == 'verify':
        pre = mem.get('pre_f', 0.0)
        moved = (bf is not None and bf > pre + 0.08) or spd > 0.08
        if moved:
            mem['phase'] = 'done'
        elif t - mem.get('verify_t', t) > 1.5:
            mem['foot'] = None
            mem['phase'] = 'search'

    ph = mem['phase']

    # Late-game fallback: if we have any close estimate, just try a kick.
    if ph in ('search', 'approach') and t > 52.0 and have and bf <= 0.22:
        mem['foot'] = 'left' if (bl is None or bl >= 0) else 'right'
        mem['phase'] = 'settle'
        mem['settle_t'] = t
        ph = 'settle'

    # ---------------- actions ----------------
    if ph == 'search':
        # Forward arc so the gait actually rotates and sweeps the camera.
        out['vx'] = 0.14
        out['wz'] = 1.1 * mem['sdir']
        out['head_down'] = _clip(0.33 + 0.17 * math.sin(t * 1.1), 0.18, 0.55)
        # If we have a stale-ish estimate, steer roughly toward it while moving.
        if have and age is not None and age < 3.0 and bearing is not None:
            out['wz'] = _clip(1.3 * bearing + 0.3 * mem['sdir'], -1.4, 1.4)

    elif ph == 'approach':
        foot = mem['foot'] or 'left'
        tgt = TB if foot == 'left' else -TB
        err = bearing - tgt
        # keep forward speed up for steering authority
        if bf > 0.35:
            vx = 0.22
        elif bf > 0.20:
            vx = 0.15
        else:
            vx = 0.10
        # slow and rescan if estimate is stale
        if age is not None and age > 2.0:
            vx *= 0.5
            out['head_down'] = _clip(0.33 + 0.17 * math.sin(t * 1.6), 0.18, 0.55)
        else:
            out['head_down'] = _clip(0.30 + 0.9 * (0.30 - min(bf, 0.30)), 0.30, 0.55)
        wz = _clip(2.6 * err, -1.3, 1.3)
        # nudge past deadband (we have forward motion, so turning works)
        if 0.0 < abs(wz) < 0.4:
            wz = 0.4 * (1 if wz > 0 else -1)
        out['vx'] = vx
        out['wz'] = wz

    elif ph == 'settle':
        out['vx'] = 0.0
        out['wz'] = 0.0
        out['head_down'] = 0.0

    elif ph == 'do_kick':
        out['vx'] = 0.0
        out['wz'] = 0.0
        out['head_down'] = 0.0
        # pick foot from where the ball actually is (left foot: positive left)
        if bl is not None:
            mem['foot'] = 'left' if bl >= 0.0 else 'right'
        out['kick'] = mem.get('foot') or 'left'
        mem['pre_f'] = bf if bf is not None else 0.0
        mem['kick_t'] = t
        mem['phase'] = 'wait_kick'

    elif ph == 'wait_kick':
        out['vx'] = 0.0
        out['wz'] = 0.0
        out['head_down'] = 0.0

    elif ph == 'verify':
        out['head_down'] = 0.3

    else:  # done
        out['vx'] = 0.0
        out['wz'] = 0.0
        out['head_down'] = 0.3

    out['vx'] = _clip(out['vx'], -0.3, 0.3)
    out['wz'] = _clip(out['wz'], -1.5, 1.5)
    out['head_down'] = _clip(out['head_down'], 0.0, 0.6)
    return out
