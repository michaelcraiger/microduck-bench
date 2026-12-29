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

    # Commands ignored while a kick swing runs.
    if obs.get('kicking'):
        out['head_down'] = 0.0
        return out

    bearing = math.atan2(bl, bf) if have else 0.0
    fresh = (age is not None and age < 1.5)

    YL = 0.045          # target lateral offset: ball beside the kicking foot
    COMMIT_F = 0.22     # trunk-fwd dist that puts the ball ~0.06-0.10 ahead of foot
    ALIGN = 0.030       # lateral tolerance at commit
    ph = mem['phase']

    def pick_foot():
        return 'left' if (bl is None or bl >= 0.0) else 'right'

    # ---------------- transitions ----------------
    if ph == 'search':
        if have and fresh:
            mem['foot'] = pick_foot()
            mem['sdir'] = 1.0 if bl >= 0 else -1.0
            mem['phase'] = 'approach'

    elif ph == 'approach':
        # Only give up on a ball that is BOTH stale and still far.
        if (not have) or (age is not None and age > 4.0 and bf > 0.35):
            mem['phase'] = 'search'
        else:
            foot = mem['foot'] or pick_foot()
            yL = YL if foot == 'left' else -YL
            aligned = abs(bl - yL) < ALIGN
            if bf <= COMMIT_F and aligned:
                mem['phase'] = 'settle'; mem['settle_t'] = t; mem['pre_f'] = bf
            elif bf <= 0.145:
                # too close to keep creeping without pushing: commit best-effort
                mem['foot'] = pick_foot()
                mem['phase'] = 'settle'; mem['settle_t'] = t; mem['pre_f'] = bf

    elif ph == 'settle':
        if t - mem['settle_t'] > 1.0 and hd <= 0.10:
            mem['phase'] = 'kick'
        elif t - mem['settle_t'] > 3.0:
            mem['phase'] = 'kick'

    elif ph == 'wait':
        if t - mem['kick_t'] > 0.9 and not obs.get('kicking'):
            mem['phase'] = 'verify'; mem['verify_t'] = t

    elif ph == 'verify':
        moved = spd > 0.12 or (have and bf > mem.get('pre_f', 0.0) + 0.15)
        if moved:
            mem['phase'] = 'done'
        elif t - mem['verify_t'] > 1.5:
            mem['foot'] = None
            mem['phase'] = 'search'

    # End-game: with any close fix left, take the shot rather than time out.
    if ph in ('search', 'approach') and t > 50.0 and have and bf <= 0.30:
        mem['foot'] = pick_foot()
        mem['phase'] = 'settle'; mem['settle_t'] = t; mem['pre_f'] = bf
        ph = 'settle'

    ph = mem['phase']

    # ---------------- actions ----------------
    if ph == 'search':
        # Forward arc so the learned gait actually rotates and sweeps the camera.
        out['vx'] = 0.16
        if have and age is not None and age < 3.0:
            w = 1.6 * bearing
            if abs(w) < 0.45:
                w = 0.45 * (1 if bearing >= 0 else -1)
            out['wz'] = _clip(w, -1.2, 1.2)
        else:
            out['wz'] = 1.1 * mem['sdir']
        out['head_down'] = _clip(0.36 + 0.18 * math.sin(t * 1.1), 0.20, 0.56)

    elif ph == 'approach':
        foot = mem['foot'] or 'left'
        yL = YL if foot == 'left' else -YL
        # Keep forward speed where the gait reliably walks (low vx stalls).
        out['vx'] = 0.22
        # Continuously steer the ball onto the kicking-foot offset.
        # wz>0 (turn left) decreases bl, so drive wz with (bl - yL).
        err = bl - yL
        w = _clip(3.5 * err, -0.9, 0.9)
        if abs(err) > 0.02 and abs(w) < 0.40:
            w = 0.40 * (1 if w > 0 else -1)
        out['wz'] = w
        # If the fix is going stale, sweep the head to reacquire.
        if age is not None and age > 2.0:
            out['head_down'] = _clip(0.40 + 0.15 * math.sin(t * 1.6), 0.25, 0.56)
        elif bf > 0.50:
            out['head_down'] = 0.32
        elif bf > 0.30:
            out['head_down'] = 0.44
        else:
            out['head_down'] = 0.50

    elif ph == 'settle':
        out['vx'] = 0.0; out['wz'] = 0.0; out['head_down'] = 0.0

    elif ph == 'kick':
        out['vx'] = 0.0; out['wz'] = 0.0; out['head_down'] = 0.0
        # Prefer a fresh sighting to choose the foot; else keep approach choice.
        if vis and age is not None and age < 0.8 and abs(bl) > 0.005:
            mem['foot'] = 'left' if bl >= 0.0 else 'right'
        out['kick'] = mem.get('foot') or 'left'
        mem['pre_f'] = bf if have else mem.get('pre_f', 0.0)
        mem['kick_t'] = t
        mem['phase'] = 'wait'

    elif ph == 'wait':
        out['vx'] = 0.0; out['wz'] = 0.0; out['head_down'] = 0.0

    elif ph == 'verify':
        out['head_down'] = 0.35

    else:  # done
        out['vx'] = 0.0; out['wz'] = 0.0; out['head_down'] = 0.35

    out['vx'] = _clip(out['vx'], -0.3, 0.3)
    out['wz'] = _clip(out['wz'], -1.5, 1.5)
    out['head_down'] = _clip(out['head_down'], 0.0, 0.6)
    return out
