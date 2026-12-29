import math


def clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def act(obs, mem):
    t = obs['time_s']
    if 'init' not in mem:
        mem['init'] = True
        mem['phase'] = 'search'
        mem['t0'] = t
        mem['dir'] = 1.0
        mem['foot'] = None
        mem['have'] = False
        mem['bx'] = 0.0
        mem['by'] = 0.0
        mem['seen_t'] = -100.0
        mem['kicks'] = 0
        mem['tries'] = 0

    # Commands are ignored during a kick; just hold.
    if obs['kicking']:
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    x = obs['x_m']; y = obs['y_m']; yaw = obs['yaw_rad']
    vis = obs['ball_visible']
    bf = obs['ball_forward_m']; bl = obs['ball_left_m']
    age = obs['ball_age_s']
    spd = obs['ball_speed_mps'] or 0.0
    cy = math.cos(yaw); sy = math.sin(yaw)
    ph = mem['phase']

    def setp(p):
        mem['phase'] = p
        mem['t0'] = t

    # ---- maintain a FILTERED world-frame ball estimate (phantom-proof) ----
    # A fresh sighting is age~0; carried values (age>0) we ignore for updates
    # and instead recompute the relative position from our own estimate.
    fresh = vis and (bf is not None) and (age is not None) and age < 0.4
    if fresh:
        d = math.hypot(bf, bl)
        wx = x + bf * cy - bl * sy
        wy = y + bf * sy + bl * cy
        if 0.03 <= d <= 1.15:
            if ph == 'done':
                # the ball may legitimately have moved after a kick
                mem['bx'] = wx; mem['by'] = wy
                mem['have'] = True; mem['seen_t'] = t
            elif (not mem['have']) or \
                 math.hypot(wx - mem['bx'], wy - mem['by']) < 0.4 or \
                 (t - mem['seen_t']) > 4.0:
                mem['bx'] = wx; mem['by'] = wy
                mem['have'] = True; mem['seen_t'] = t

    if mem['have']:
        dx = mem['bx'] - x; dy = mem['by'] - y
        ef = dx * cy + dy * sy          # forward to ball
        el = -dx * sy + dy * cy         # left of ball
        edist = math.hypot(ef, el)
        ebear = math.atan2(el, ef if ef > 0.03 else 0.03)
    else:
        ef = el = edist = ebear = None

    TURN = 1.3  # in-place turns MUST be this big or the gait ignores them

    def thead(fwd):
        f = fwd if (fwd is not None and fwd > 0.0) else 0.3
        return clamp(math.atan2(0.21, max(f, 0.13)), 0.08, 0.58)

    def sweep():
        return clamp(0.37 + 0.18 * math.sin(t * 0.9), 0.18, 0.55)

    # ---------------- SEARCH ----------------
    if ph == 'search':
        if mem['have'] and edist is not None and edist < 1.05:
            mem['foot'] = 'left' if el >= 0 else 'right'
            mem['tries'] = 0
            setp('approach')
            return {'vx': 0.0, 'wz': 0.0, 'head_down': thead(ef), 'kick': None}
        return {'vx': 0.0, 'wz': TURN * mem['dir'],
                'head_down': sweep(), 'kick': None}

    if not mem['have']:
        setp('search')
        return {'vx': 0.0, 'wz': TURN * mem['dir'],
                'head_down': sweep(), 'kick': None}

    foot = mem['foot'] or ('left' if el >= 0 else 'right')
    mem['foot'] = foot
    tbl = 0.08 if foot == 'left' else -0.08  # trunk-frame lateral kick target
    STOP = 0.16

    # ---------------- APPROACH ----------------
    if ph == 'approach':
        # Estimate looks wrong: should have re-seen it by now while still far.
        if (t - mem['seen_t']) > 3.0 and ef > 0.30:
            mem['have'] = False
            mem['dir'] = 1.0 if (ebear or 0.0) >= 0 else -1.0
            setp('search')
            return {'vx': 0.0, 'wz': TURN * mem['dir'],
                    'head_down': sweep(), 'kick': None}

        if ef <= STOP:
            setp('settle')
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

        head = thead(ef)
        # Far and well off to the side: turn in place to face it (full TURN).
        if ef > 0.30 and abs(ebear) > 0.45:
            w = TURN if ebear > 0 else -TURN
            return {'vx': 0.0, 'wz': w, 'head_down': head, 'kick': None}

        # Walk at full speed, steering the ball onto the kicking foot.
        # wz>0 (turn left) lowers ball_left; finish nearly straight to lock it.
        err = el - tbl
        if ef > 0.35:
            lim = 0.7
        elif ef > 0.22:
            lim = 0.45
        else:
            lim = 0.30
        wz = clamp(5.0 * err, -lim, lim)
        return {'vx': 0.3, 'wz': wz, 'head_down': head, 'kick': None}

    # ---------------- FWD_NUDGE (stopped a touch short) ----------------
    if ph == 'fwd_nudge':
        if ef <= 0.15 or (t - mem['t0']) > 1.2:
            setp('settle')
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
        wz = clamp(5.0 * (el - tbl), -0.30, 0.30)
        return {'vx': 0.3, 'wz': wz, 'head_down': thead(ef), 'kick': None}

    # ---------------- SETTLE then KICK ----------------
    if ph == 'settle':
        if t - mem['t0'] < 1.0:
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

        kfoot = 'left' if el >= 0 else 'right'
        tr = mem.get('tries', 0)
        if tr >= 4:  # relax the window after a few failed alignments
            fwd_lo, fwd_hi, side_lo, side_hi = 0.07, 0.17, 0.03, 0.14
        else:
            fwd_lo, fwd_hi, side_lo, side_hi = 0.085, 0.16, 0.045, 0.125
        if kfoot == 'left':
            side_ok = side_lo <= el <= side_hi
        else:
            side_ok = -side_hi <= el <= -side_lo
        fwd_ok = fwd_lo <= ef <= fwd_hi
        late = t > 50.0
        force = tr >= 7

        # Take the shot: a kick is an independent chance, so don't dither.
        if (fwd_ok and side_ok) or \
           (late and 0.0 < ef <= 0.20 and abs(el) <= 0.14) or \
           (force and 0.03 < ef <= 0.20 and abs(el) <= 0.16):
            mem['foot'] = kfoot
            mem['kicks'] += 1
            mem['tries'] = 0
            setp('done')
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': kfoot}

        mem['tries'] = tr + 1
        if ef > fwd_hi:
            setp('fwd_nudge')
            return {'vx': 0.0, 'wz': 0.0, 'head_down': thead(ef), 'kick': None}
        # Too close or laterally off: back up to re-approach with steering room.
        setp('backup')
        return {'vx': -0.3, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    # ---------------- BACKUP ----------------
    if ph == 'backup':
        if (edist is not None and edist > 0.30) or (t - mem['t0']) > 3.5:
            setp('approach')
            return {'vx': 0.0, 'wz': 0.0, 'head_down': thead(ef), 'kick': None}
        return {'vx': -0.3, 'wz': 0.0, 'head_down': thead(ef), 'kick': None}

    # ---------------- DONE (verify, else keep shooting) ----------------
    if ph == 'done':
        recent = fresh or ((t - mem['seen_t']) < 0.5)
        if recent and edist is not None and edist > 0.32:
            # Ball sent away -> success; stand still, don't risk a fall.
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
        if recent and edist is not None and edist <= 0.32:
            # Whiff -> ball still near; back up and take another shot.
            mem['tries'] = 0
            setp('backup')
            return {'vx': -0.3, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
        if (t - mem['t0']) < 2.5:
            return {'vx': 0.0, 'wz': 0.0, 'head_down': sweep(), 'kick': None}
        mem['have'] = False
        setp('search')
        return {'vx': 0.0, 'wz': TURN * mem['dir'],
                'head_down': sweep(), 'kick': None}

    return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.4, 'kick': None}
