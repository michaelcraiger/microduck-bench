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

    YL = 0.045        # target lateral offset: ball beside the kicking foot
    COMMIT_F = 0.13   # trunk-fwd distance to stop and kick
    ph = mem['phase']

    def foot_sign():
        return 1.0 if (mem['foot'] or 'left') == 'left' else -1.0

    def choose_foot():
        if bl is None:
            return mem['foot'] or 'left'
        return 'left' if bl >= 0.0 else 'right'

    def start_approach():
        mem['foot'] = choose_foot()
        mem['sdir'] = 1.0 if (bl is None or bl >= 0) else -1.0
        mem['bf_min'] = bf if bf is not None else 9.9
        mem['bf_min_t'] = t
        mem['phase'] = 'approach'

    def commit():
        mem['foot'] = choose_foot()
        mem['phase'] = 'settle'
        mem['settle_t'] = t
        mem['pre_f'] = bf if bf is not None else 0.0

    # ---------------- transitions ----------------
    if ph == 'search':
        if have and fresh:
            start_approach()

    elif ph == 'approach':
        yT = YL * foot_sign()
        err = (bl - yT) if bl is not None else 0.0
        if bf is not None and bf < mem['bf_min'] - 0.015:
            mem['bf_min'] = bf
            mem['bf_min_t'] = t
        stalled = (bf is not None and bf < 0.30 and t - mem['bf_min_t'] > 6.0)

        if (not have) or (age is not None and age > 5.0 and bf is not None and bf > 0.40):
            mem['phase'] = 'search'
        elif bf is not None and bf <= COMMIT_F:
            commit()
        elif age is not None and age > 3.0 and bf is not None and bf < 0.26:
            commit()                      # close but lost sight: take the shot
        elif stalled:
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
        if t - mem['rec_t'] > 0.8:
            mem['foot'] = None
            mem['bf_min'] = 9.9
            mem['phase'] = 'search'

    # End-game: with any close-ish fix left, take a shot rather than time out.
    if ph in ('search', 'approach') and t > 52.0 and have and bf is not None and bf <= 0.33:
        commit()
        ph = 'settle'

    ph = mem['phase']

    # ---------------- actions ----------------
    if ph == 'search':
        # Keep vx high enough that the learned gait actually steps (and thus
        # rotates); low vx stalls the whole gait.
        out['vx'] = 0.16
        if have and age is not None and age < 2.5:
            w = 1.8 * bearing
            if abs(w) < 0.6:
                w = 0.6 * (1 if bearing >= 0 else -1)
            out['wz'] = _clip(w, -1.2, 1.2)
        else:
            out['wz'] = 1.1 * mem['sdir']
        out['head_down'] = _clip(0.38 + 0.16 * math.sin(t * 0.9), 0.22, 0.55)

    elif ph == 'approach':
        yT = YL * foot_sign()
        err = (bl - yT) if bl is not None else 0.0
        # Bang-bang steering: either turn HARD or go perfectly straight.
        # A persistent moderate wz (~0.4) makes the gait walk in place.
        if abs(err) > 0.05:
            w = 6.0 * err
            if abs(w) < 0.8:
                w = 0.8 * (1 if err > 0 else -1)
            out['wz'] = _clip(w, -1.1, 1.1)
            out['vx'] = 0.16                       # keep stepping while turning
        else:
            out['wz'] = 0.0                        # aligned: straight line
            out['vx'] = 0.22 if (bf is None or bf > 0.30) else 0.18

        # Keep ball in view (beak hides the near floor), sweep if it goes stale.
        if age is not None and age > 2.0:
            out['head_down'] = _clip(0.42 + 0.13 * math.sin(t * 1.5), 0.28, 0.55)
        elif bf is None or bf > 0.50:
            out['head_down'] = 0.34
        elif bf > 0.32:
            out['head_down'] = 0.46
        else:
            out['head_down'] = 0.56

    elif ph == 'settle':
        out['vx'] = 0.0
        out['wz'] = 0.0
        out['head_down'] = 0.0

    elif ph == 'kick':
        out['vx'] = 0.0
        out['wz'] = 0.0
        out['head_down'] = 0.0
        if bl is not None and abs(bl) > 0.01:
            mem['foot'] = 'left' if bl >= 0 else 'right'
        out['kick'] = mem.get('foot') or 'left'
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
        out['head_down'] = 0.30

    out['vx'] = _clip(out['vx'], -0.3, 0.3)
    out['wz'] = _clip(out['wz'], -1.5, 1.5)
    out['head_down'] = _clip(out['head_down'], 0.0, 0.6)
    return out
