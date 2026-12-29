import math


def clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def act(obs, mem):
    t = obs['time_s']
    if 'phase' not in mem:
        mem['phase'] = 'search'
        mem['t0'] = t
        mem['dir'] = 1.0
        mem['foot'] = None
        mem['kicks'] = 0
        mem['has_est'] = False
        mem['wbx'] = 0.0
        mem['wby'] = 0.0
        mem['last_seen'] = -100.0

    # Commands ignored during a kick; just hold.
    if obs['kicking']:
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    x = obs['x_m']
    y = obs['y_m']
    yaw = obs['yaw_rad']
    vis = obs['ball_visible']
    bf = obs['ball_forward_m']
    bl = obs['ball_left_m']
    age = obs['ball_age_s']
    spd = obs['ball_speed_mps'] or 0.0

    cy = math.cos(yaw)
    sy = math.sin(yaw)

    def setp(p):
        mem['phase'] = p
        mem['t0'] = t

    # ---- update world-frame ball estimate from plausible fresh sightings ----
    fresh = vis and (bf is not None) and (age is not None) and age < 0.5
    if fresh and math.hypot(bf, bl) <= 1.15:
        wbx = x + bf * cy - bl * sy
        wby = y + bf * sy + bl * cy
        ok = True
        if mem['has_est'] and (t - mem['last_seen']) < 1.5:
            # reject sudden large jumps (phantom / glitch) while we were tracking
            if math.hypot(wbx - mem['wbx'], wby - mem['wby']) > 0.6:
                ok = False
        if ok:
            mem['wbx'] = wbx
            mem['wby'] = wby
            mem['has_est'] = True
            mem['last_seen'] = t

    # ---- relative estimate from our own world model (immune to phantoms) ----
    if mem['has_est']:
        dx = mem['wbx'] - x
        dy = mem['wby'] - y
        ef = dx * cy + dy * sy
        el = -dx * sy + dy * cy
        edist = math.hypot(ef, el)
        ebear = math.atan2(el, max(ef, 0.03))
    else:
        ef = el = edist = ebear = None

    TURN = 1.3  # must be this large to rotate in place

    def track_head(fwd):
        return clamp(math.atan2(0.21, max(fwd, 0.13)), 0.08, 0.58)

    def sweep():
        return clamp(0.37 + 0.18 * math.sin(t * 0.9), 0.18, 0.55)

    ph = mem['phase']

    # ---------------- SEARCH ----------------
    if ph == 'search':
        if mem['has_est'] and edist is not None and edist < 1.1:
            if mem['foot'] is None:
                mem['foot'] = 'left' if el >= 0 else 'right'
            setp('approach')
            return {'vx': 0.0, 'wz': 0.0, 'head_down': track_head(ef),
                    'kick': None}
        return {'vx': 0.0, 'wz': TURN * mem['dir'],
                'head_down': sweep(), 'kick': None}

    if not mem['has_est']:
        setp('search')
        return {'vx': 0.0, 'wz': TURN * mem['dir'],
                'head_down': sweep(), 'kick': None}

    foot = mem['foot'] or ('left' if el >= 0 else 'right')
    mem['foot'] = foot
    tbl = 0.05 if foot == 'left' else -0.05
    COMMIT = 0.13

    # ---------------- APPROACH ----------------
    if ph == 'approach':
        if ef <= COMMIT or (t > 55.0 and ef <= 0.22):
            setp('settle')
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

        # Estimate looks wrong: should be visible but we haven't seen it.
        if (t - mem['last_seen']) > 2.2 and ef > 0.25:
            setp('relocate')
            return {'vx': 0.0, 'wz': 0.0, 'head_down': track_head(ef),
                    'kick': None}

        head = track_head(ef)

        # Face the ball first if it is well off to the side (avoid curving).
        if ef > 0.28 and abs(ebear) > 0.32:
            w = clamp(2.0 * ebear, -TURN, TURN)
            if abs(w) < 0.7:
                w = 0.7 if w > 0 else -0.7
            return {'vx': 0.0, 'wz': w, 'head_down': head, 'kick': None}

        # Walk in, steering the ball onto the kicking foot.
        # wz>0 (turn left) lowers ball_left; wz<0 raises it.
        err = el - tbl
        if ef > 0.30:
            wz = clamp(6.0 * err, -0.7, 0.7)
            vx = 0.3
        else:
            wz = clamp(6.0 * err, -0.5, 0.5)
            vx = 0.2  # slower near the ball to avoid shoving it
        return {'vx': vx, 'wz': wz, 'head_down': head, 'kick': None}

    # ---------------- RELOCATE (turn toward estimate to re-see) ----------
    if ph == 'relocate':
        if (t - mem['last_seen']) < 0.4:
            setp('approach')
            return {'vx': 0.0, 'wz': 0.0, 'head_down': track_head(ef),
                    'kick': None}
        if t - mem['t0'] > 5.0:
            mem['has_est'] = False
            mem['dir'] = 1.0 if ebear >= 0 else -1.0
            setp('search')
            return {'vx': 0.0, 'wz': TURN * mem['dir'],
                    'head_down': sweep(), 'kick': None}
        d = 1.0 if ebear >= 0 else -1.0
        return {'vx': 0.0, 'wz': 0.8 * d, 'head_down': track_head(ef),
                'kick': None}

    # ---------------- SETTLE then KICK ----------------
    if ph == 'settle':
        if t - mem['t0'] < 1.0:
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
        foot = 'left' if el >= 0 else 'right'
        mem['foot'] = foot
        if foot == 'left':
            side_ok = 0.01 <= el <= 0.14
        else:
            side_ok = -0.14 <= el <= -0.01
        fwd_ok = 0.03 <= ef <= 0.17
        late = t > 50.0
        if (fwd_ok and side_ok) or (late and 0.0 <= ef <= 0.20 and
                                    abs(el) <= 0.15):
            mem['kicks'] += 1
            setp('done')
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': foot}
        # Misaligned -> back up and re-approach.
        setp('backup')
        return {'vx': -0.3, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    # ---------------- DONE (verify success, else retry) ----------------
    if ph == 'done':
        recent = (t - mem['last_seen']) < 0.5
        if recent and (edist > 0.28 or spd > 0.10):
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
        if recent and edist <= 0.28:
            setp('backup')
            return {'vx': -0.3, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
        if t - mem['t0'] < 2.5:
            return {'vx': 0.0, 'wz': 0.0, 'head_down': sweep(), 'kick': None}
        setp('backup')
        return {'vx': -0.3, 'wz': 0.0, 'head_down': track_head(ef),
                'kick': None}

    # ---------------- BACKUP (retreat to re-see the ball) ----------------
    if ph == 'backup':
        if edist is not None and edist > 0.32:
            setp('approach')
            return {'vx': 0.0, 'wz': 0.0, 'head_down': track_head(ef),
                    'kick': None}
        if t - mem['t0'] > 3.0:
            setp('search')
            return {'vx': 0.0, 'wz': TURN * mem['dir'],
                    'head_down': sweep(), 'kick': None}
        return {'vx': -0.3, 'wz': 0.0, 'head_down': track_head(ef),
                'kick': None}

    return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.4, 'kick': None}
