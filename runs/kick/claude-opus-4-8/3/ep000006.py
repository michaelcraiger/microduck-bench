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

    out = {'vx': 0.0, 'wz': 0.0, 'head_down': 0.35, 'kick': None}

    # Commands ignored while a kick swing executes.
    if obs.get('kicking'):
        out['head_down'] = 0.0
        return out

    fresh = (age is not None and age < 1.2)
    bearing = math.atan2(bl, bf) if have else 0.0

    YL = 0.042          # target lateral offset (ball beside the kicking foot)
    COMMIT_F = 0.115    # trunk-forward dist at which we stop to kick
    ph = mem['phase']

    # ---------------- transitions ----------------
    if ph == 'search':
        if vis and fresh:
            mem['foot'] = 'left' if bl >= 0.0 else 'right'
            mem['phase'] = 'approach'

    elif ph == 'approach':
        # Only abandon if the estimate is both stale AND still far.
        if (not have) or (age is not None and age > 5.0 and bf > 0.30):
            mem['phase'] = 'search'
        elif bf <= COMMIT_F:
            mem['phase'] = 'settle'
            mem['settle_t'] = t
            mem['pre_f'] = bf

    elif ph == 'settle':
        if t - mem.get('settle_t', t) > 1.0 and hd <= 0.08:
            mem['phase'] = 'do_kick'
        elif t - mem.get('settle_t', t) > 3.0:
            mem['phase'] = 'do_kick'

    elif ph == 'wait_kick':
        if t - mem.get('kick_t', t) > 0.9 and not obs.get('kicking'):
            mem['phase'] = 'verify'
            mem['verify_t'] = t

    elif ph == 'verify':
        moved = spd > 0.12 or (have and bf is not None and
                               bf > mem.get('pre_f', 0.0) + 0.15)
        if moved:
            mem['phase'] = 'done'
        elif t - mem.get('verify_t', t) > 1.5:
            mem['foot'] = None
            mem['phase'] = 'search'

    # Last-chance commit near the end of the clock.
    if ph in ('search', 'approach') and t > 55.0 and have and bf <= 0.25:
        mem['foot'] = 'left' if (bl is None or bl >= 0) else 'right'
        mem['phase'] = 'settle'
        mem['settle_t'] = t
        mem['pre_f'] = bf
        ph = 'settle'

    ph = mem['phase']

    # ---------------- actions ----------------
    if ph == 'search':
        # Forward arc so the gait actually rotates and sweeps the camera.
        out['vx'] = 0.14
        if have and age is not None and age < 3.0:
            out['wz'] = _clip(1.4 * bearing, -1.2, 1.2)
            if abs(out['wz']) < 0.45:
                out['wz'] = 0.45 * (1 if bearing >= 0 else -1)
        else:
            out['wz'] = 1.1 * mem['sdir']
        out['head_down'] = _clip(0.36 + 0.18 * math.sin(t * 1.1), 0.20, 0.56)

    elif ph == 'approach':
        foot = mem['foot'] or 'left'
        yL = YL if foot == 'left' else -YL
        err = bl - yL  # +err => ball too far left => turn left (wz>0)

        # Forward speed: brisk when far, creep when close/blind.
        if bf > 0.45:
            vx = 0.22
        elif bf > 0.30:
            vx = 0.16
        else:
            vx = 0.12  # close/blind creep, straight-ish
        out['vx'] = vx

        wz = _clip(3.0 * err, -1.1, 1.1)
        if abs(err) > 0.03 and abs(wz) < 0.4:
            wz = 0.4 * (1 if wz > 0 else -1)
        out['wz'] = wz

        # Head down hard when close to keep the ball in view as long as
        # possible; beak blocks the near-ground so it will vanish ~bf<0.3.
        if bf > 0.5:
            out['head_down'] = 0.36
        elif bf > 0.3:
            out['head_down'] = 0.50
        else:
            out['head_down'] = 0.58

    elif ph == 'settle':
        out['vx'] = 0.0
        out['wz'] = 0.0
        out['head_down'] = 0.0

    elif ph == 'do_kick':
        out['vx'] = 0.0
        out['wz'] = 0.0
        out['head_down'] = 0.0
        if bl is not None:
            mem['foot'] = 'left' if bl >= 0.0 else 'right'
        out['kick'] = mem.get('foot') or 'left'
        mem['pre_f'] = bf if bf is not None else mem.get('pre_f', 0.0)
        mem['kick_t'] = t
        mem['phase'] = 'wait_kick'

    elif ph == 'wait_kick':
        out['vx'] = 0.0
        out['wz'] = 0.0
        out['head_down'] = 0.0

    elif ph == 'verify':
        out['head_down'] = 0.35

    else:  # done
        out['vx'] = 0.0
        out['wz'] = 0.0
        out['head_down'] = 0.35

    out['vx'] = _clip(out['vx'], -0.3, 0.3)
    out['wz'] = _clip(out['wz'], -1.5, 1.5)
    out['head_down'] = _clip(out['head_down'], 0.0, 0.6)
    return out
