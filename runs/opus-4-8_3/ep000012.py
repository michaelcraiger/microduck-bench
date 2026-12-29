import math


def _clip(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def act(obs, mem):
    t = obs['time_s']
    mem.setdefault('phase', 'search')
    mem.setdefault('foot', None)
    mem.setdefault('sdir', 1.0)
    mem.setdefault('bf_min', 9.9)
    mem.setdefault('bf_min_t', 0.0)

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

    bearing = math.atan2(bl, bf) if have else 0.0
    fresh = (age is not None and age < 1.5)

    # Kick connects when ball ~0.06-0.10 fwd of foot, 0.02-0.065 to its side.
    # In trunk frame that is bf ~0.17-0.21 and |bl| ~0.04-0.08 on the foot side.
    COMMIT_F = 0.215      # trunk-fwd distance to stop and kick
    STALL_F = 0.165       # cannot physically get closer than this
    YL = 0.055            # target lateral offset: ball beside the kicking foot
    ph = mem['phase']

    def pick_foot_by_bl():
        if bl is None:
            return mem['foot'] or 'right'
        if bl > 0.015:
            return 'left'
        if bl < -0.015:
            return 'right'
        return mem['foot'] or 'right'

    def enter_approach():
        mem['foot'] = pick_foot_by_bl()
        mem['sdir'] = 1.0 if (bl is None or bl >= 0) else -1.0
        mem['bf_min'] = bf if bf is not None else 9.9
        mem['bf_min_t'] = t
        mem['phase'] = 'approach'

    def commit():
        mem['phase'] = 'settle'
        mem['settle_t'] = t
        mem['pre_f'] = bf if bf is not None else 0.0

    # ---------------- transitions ----------------
    if ph == 'search':
        if have and fresh:
            enter_approach()

    elif ph == 'approach':
        foot = mem['foot'] or 'right'
        yT = YL if foot == 'left' else -YL
        err = bl - yT
        aligned = abs(err) < 0.07
        # track forward progress for stall detection
        if bf is not None and bf < mem['bf_min'] - 0.02:
            mem['bf_min'] = bf
            mem['bf_min_t'] = t
        stalled = (bf is not None and bf < 0.40 and t - mem['bf_min_t'] > 5.0)

        if (not have) or (age is not None and age > 4.5 and bf > 0.38):
            mem['phase'] = 'search'
        elif bf is not None and bf <= STALL_F:
            commit()                       # as close as we can get: take it
        elif bf is not None and bf <= COMMIT_F and aligned:
            commit()
        elif stalled:
            mem['foot'] = pick_foot_by_bl()
            commit()

    elif ph == 'settle':
        if (t - mem['settle_t'] > 1.0 and hd <= 0.12) or t - mem['settle_t'] > 2.5:
            mem['phase'] = 'kick'

    elif ph == 'wait':
        if t - mem['kick_t'] > 1.0 and not obs.get('kicking'):
            mem['phase'] = 'recover'
            mem['rec_t'] = t

    elif ph == 'recover':
        # Never declare success ourselves; just reset and keep trying.
        if t - mem['rec_t'] > 1.2 and spd < 0.15:
            mem['foot'] = None
            mem['phase'] = 'search'

    # End-game: with any close-ish fix left, take a shot rather than time out.
    if ph in ('search', 'approach') and t > 52.0 and have and bf is not None and bf <= 0.33:
        mem['foot'] = pick_foot_by_bl()
        commit()
        ph = 'settle'

    ph = mem['phase']

    # ---------------- actions ----------------
    if ph == 'search':
        out['vx'] = 0.12
        if have and age is not None and age < 2.5:
            w = 1.6 * bearing
            if abs(w) < 0.45:
                w = 0.45 * (1 if bearing >= 0 else -1)
            out['wz'] = _clip(w, -1.2, 1.2)
        else:
            out['wz'] = 1.05 * mem['sdir']
        out['head_down'] = _clip(0.36 + 0.18 * math.sin(t * 1.1), 0.20, 0.55)

    elif ph == 'approach':
        foot = mem['foot'] or 'right'
        yT = YL if foot == 'left' else -YL
        err = bl - yT
        adir = 1.0 if err > 0 else -1.0

        if abs(err) > 0.04:
            # genuinely misaligned: turn decisively, creep slowly
            w = _clip(4.0 * err, -0.9, 0.9)
            if abs(w) < 0.45:
                w = 0.45 * adir
            out['wz'] = w
            out['vx'] = 0.13
        else:
            # aligned: go perfectly straight (preserves lateral offset)
            out['wz'] = 0.0
            out['vx'] = 0.22 if (bf is not None and bf > 0.30) else 0.16

        # Keep the ball in view as long as possible (beak hides the near floor).
        if age is not None and age > 2.0:
            out['head_down'] = _clip(0.42 + 0.14 * math.sin(t * 1.7), 0.28, 0.56)
        elif bf is None or bf > 0.50:
            out['head_down'] = 0.33
        elif bf > 0.32:
            out['head_down'] = 0.47
        else:
            out['head_down'] = 0.57

    elif ph == 'settle':
        out['vx'] = 0.0
        out['wz'] = 0.0
        out['head_down'] = 0.0

    elif ph == 'kick':
        out['vx'] = 0.0
        out['wz'] = 0.0
        out['head_down'] = 0.0
        # Final foot choice from the freshest lateral estimate.
        if bl is not None and abs(bl) > 0.015:
            mem['foot'] = 'left' if bl >= 0 else 'right'
        out['kick'] = mem.get('foot') or 'right'
        mem['pre_f'] = bf if have else mem.get('pre_f', 0.0)
        mem['kick_t'] = t
        mem['phase'] = 'wait'

    elif ph == 'wait':
        out['vx'] = 0.0
        out['wz'] = 0.0
        out['head_down'] = 0.0

    elif ph == 'recover':
        out['vx'] = 0.0
        out['wz'] = 0.0
        out['head_down'] = 0.35

    out['vx'] = _clip(out['vx'], -0.3, 0.3)
    out['wz'] = _clip(out['wz'], -1.5, 1.5)
    out['head_down'] = _clip(out['head_down'], 0.0, 0.6)
    return out
