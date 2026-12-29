import math


def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def minmag(w, m):
    # The gait ignores commands below a threshold; push nonzero commands up.
    if w == 0.0:
        return 0.0
    if abs(w) < m:
        return m if w > 0 else -m
    return w


def act(obs, mem):
    t = obs['time_s']
    if 'phase' not in mem:
        mem['phase'] = 'search'
        mem['t_enter'] = t
        mem['dir'] = 1.0
        mem['foot'] = None

    kicking = obs['kicking']
    if kicking:
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    vis = obs['ball_visible']
    bf = obs['ball_forward_m']
    bl = obs['ball_left_m']
    age = obs['ball_age_s']
    spd = obs['ball_speed_mps'] or 0.0
    have = bf is not None
    phase = mem['phase']

    def setp(p):
        mem['phase'] = p
        mem['t_enter'] = t

    if have:
        bearing = math.atan2(bl, bf)
        th = clamp(math.atan2(0.20, max(bf, 0.12)), 0.10, 0.55)
    else:
        bearing = 0.0
        th = 0.35

    SEARCH_WZ = 1.3  # must be well above the gait deadzone to actually turn

    # ---------------- SEARCH ----------------
    if phase == 'search':
        head = clamp(0.33 + 0.20 * math.sin(t * 1.1), 0.12, 0.55)
        if have and vis and bf < 1.05:
            setp('approach')
            return {'vx': 0.0, 'wz': 0.0, 'head_down': th, 'kick': None}
        return {'vx': 0.0, 'wz': SEARCH_WZ * mem['dir'],
                'head_down': head, 'kick': None}

    # Never had any fix -> keep searching.
    if not have:
        setp('search')
        return {'vx': 0.0, 'wz': SEARCH_WZ * mem['dir'],
                'head_down': 0.35, 'kick': None}

    # ---------------- APPROACH ----------------
    if phase == 'approach':
        if age is not None and age > 3.0 and bf > 0.40:
            setp('search')
            return {'vx': 0.0, 'wz': SEARCH_WZ * mem['dir'],
                    'head_down': 0.35, 'kick': None}
        if bf < 0.17:
            mem['foot'] = 'left' if bl >= -0.01 else 'right'
            setp('aim')
            return {'vx': 0.0, 'wz': 0.0, 'head_down': th, 'kick': None}
        # Face the ball with a strong bang-bang turn, else walk full speed.
        if abs(bearing) > 0.22:
            wz = minmag(clamp(1.8 * bearing, -1.2, 1.2), 0.75)
            return {'vx': 0.0, 'wz': wz, 'head_down': th, 'kick': None}
        return {'vx': 0.3, 'wz': 0.0, 'head_down': th, 'kick': None}

    # --- kick target geometry (same for the remaining phases) ---
    foot = mem['foot'] or 'left'
    mem['foot'] = foot
    s = 1.0 if foot == 'left' else -1.0
    tl = 0.045 * s
    if foot == 'left':
        in_side = 0.020 <= bl <= 0.070
        in_side_w = 0.012 <= bl <= 0.082
    else:
        in_side = -0.070 <= bl <= -0.020
        in_side_w = -0.082 <= bl <= -0.012
    in_fwd = 0.055 <= bf <= 0.105
    in_fwd_w = 0.045 <= bf <= 0.115

    # ---------------- AIM (set lateral offset, closed loop) ----------------
    if phase == 'aim':
        if in_side:
            setp('final')
            return {'vx': 0.0, 'wz': 0.0, 'head_down': th, 'kick': None}
        # Turning LEFT (+wz) shifts the ball RIGHT (ball_left decreases).
        # To increase ball_left, turn right (-wz); to decrease, turn left.
        wz = -0.8 if bl < tl else 0.8
        return {'vx': 0.0, 'wz': wz, 'head_down': th, 'kick': None}

    # ---------------- FINAL (straight creep to kick distance) ----------------
    if phase == 'final':
        if in_fwd and in_side_w:
            setp('settle')
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
        if bf < 0.045:
            return {'vx': -0.3, 'wz': 0.0, 'head_down': th, 'kick': None}
        if not in_side_w:
            setp('aim')
            return {'vx': 0.0, 'wz': 0.0, 'head_down': th, 'kick': None}
        return {'vx': 0.3, 'wz': 0.0, 'head_down': th, 'kick': None}

    # ---------------- SETTLE then KICK ----------------
    if phase == 'settle':
        if t - mem['t_enter'] < 1.2:
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
        if in_fwd_w and in_side_w and spd < 0.03:
            mem['kicks'] = mem.get('kicks', 0) + 1
            setp('done')
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': foot}
        setp('final')
        return {'vx': 0.0, 'wz': 0.0, 'head_down': th, 'kick': None}

    # ---------------- DONE (verify, retry only on fresh data) ----------------
    if phase == 'done':
        head = clamp(0.33 + 0.20 * math.sin(t * 1.3), 0.12, 0.55)
        fresh = (age is not None) and age < 0.6 and vis
        if fresh and bf > 0.25:
            # Ball clearly moved away -> success; stand still (don't risk a fall).
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
        if fresh and bf <= 0.25 and spd < 0.04:
            # Still near and not moving -> the kick missed; retry with real data.
            setp('approach')
            return {'vx': 0.0, 'wz': 0.0, 'head_down': th, 'kick': None}
        # No fresh sighting: scan in place to reacquire (no forward motion).
        return {'vx': 0.0, 'wz': SEARCH_WZ * mem['dir'],
                'head_down': head, 'kick': None}

    return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.35, 'kick': None}
