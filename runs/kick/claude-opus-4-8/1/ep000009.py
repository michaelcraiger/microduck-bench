import math


def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def act(obs, mem):
    t = obs['time_s']
    if 'phase' not in mem:
        mem['phase'] = 'search'
        mem['t0'] = t
        mem['dir'] = 1.0
        mem['foot'] = None
        mem['kicks'] = 0

    # Commands are ignored during a kick; just hold.
    if obs['kicking']:
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    vis = obs['ball_visible']
    bf = obs['ball_forward_m']
    bl = obs['ball_left_m']
    age = obs['ball_age_s']
    spd = obs['ball_speed_mps'] or 0.0
    have = bf is not None
    ph = mem['phase']

    def setp(p):
        mem['phase'] = p
        mem['t0'] = t

    TURN = 1.3  # must be this large to rotate in place

    def track_head(fwd):
        # Keep a ground ball (camera ~0.21 m up) in view as long as possible.
        return clamp(math.atan2(0.21, max(fwd, 0.13)), 0.05, 0.58)

    def sweep():
        return clamp(0.37 + 0.18 * math.sin(t * 0.9), 0.18, 0.55)

    # ---------------- SEARCH ----------------
    if ph == 'search':
        if vis and have and bf < 1.2:
            if mem['foot'] is None:
                mem['foot'] = 'left' if bl >= 0 else 'right'
            setp('approach')
            return {'vx': 0.0, 'wz': 0.0, 'head_down': track_head(bf),
                    'kick': None}
        return {'vx': 0.0, 'wz': TURN * mem['dir'],
                'head_down': sweep(), 'kick': None}

    # Never had any fix -> keep searching.
    if not have:
        setp('search')
        return {'vx': 0.0, 'wz': TURN * mem['dir'],
                'head_down': sweep(), 'kick': None}

    foot = mem['foot'] or ('left' if bl >= 0 else 'right')
    mem['foot'] = foot
    tbl = 0.045 if foot == 'left' else -0.045
    STOP = 0.13  # stop short; the coast lands the ball at ~0.07-0.09 m

    # ---------------- APPROACH (track head the whole way) ----------------
    if ph == 'approach':
        head = track_head(bf)

        # Close enough: stop and set up the kick.
        if bf <= STOP:
            setp('settle')
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

        # Only re-search if the ball is truly lost AND still far. When lost
        # but close, keep walking blind on odometry straight to the kick.
        if (not vis) and age is not None and age > 2.5 and bf > 0.33:
            mem['dir'] = 1.0 if bl >= 0 else -1.0
            setp('search')
            return {'vx': 0.0, 'wz': TURN * mem['dir'],
                    'head_down': sweep(), 'kick': None}

        bearing = math.atan2(bl, max(bf, 0.05))

        # Far and well off to the side: face it by turning in place first,
        # so steering-while-walking doesn't curve the path away.
        if bf > 0.30 and abs(bearing) > 0.35:
            w = clamp(2.0 * bearing, -1.2, 1.2)
            if abs(w) < 0.7:
                w = 0.7 if w > 0 else -0.7
            return {'vx': 0.0, 'wz': w, 'head_down': head, 'kick': None}

        # Walk straight at full speed, steering the ball onto the kicking
        # foot. wz>0 (turn left) lowers ball_left; wz<0 raises it.
        err = bl - tbl
        lim = 0.5 if bf < 0.25 else 0.75
        wz = clamp(6.0 * err, -lim, lim)
        return {'vx': 0.3, 'wz': wz, 'head_down': head, 'kick': None}

    # ---------------- SETTLE then KICK ----------------
    if ph == 'settle':
        # Hold still with a level head so the robot stops and the ball coasts
        # into the sweet spot.
        if t - mem['t0'] < 1.2:
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
        # Grossly misaligned (overshot past the ball, or way off to a side) ->
        # don't waste the kick; back up and re-approach.
        if abs(bl) > 0.13 or bf > 0.22 or bf < -0.02:
            setp('backup')
            return {'vx': -0.3, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
        mem['kicks'] = mem.get('kicks', 0) + 1
        setp('done')
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': foot}

    # ---------------- DONE (verify, else retry) ----------------
    if ph == 'done':
        fresh = vis and age is not None and age < 0.8
        if fresh and (bf > 0.30 or spd > 0.10):
            # Ball sent away -> success. Stand still; don't risk a fall.
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
        if fresh and bf <= 0.30:
            # Whiffed, ball still close -> back up to re-see it and retry.
            setp('backup')
            return {'vx': -0.3, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
        if t - mem['t0'] < 2.0:
            return {'vx': 0.0, 'wz': 0.0, 'head_down': sweep(), 'kick': None}
        setp('backup')
        return {'vx': -0.3, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    # ---------------- BACKUP (retreat to re-see the ball) ----------------
    if ph == 'backup':
        if vis and have and bf > 0.33:
            setp('approach')
            return {'vx': 0.0, 'wz': 0.0, 'head_down': track_head(bf),
                    'kick': None}
        if t - mem['t0'] > 3.0:
            mem['dir'] = 1.0 if bl >= 0 else -1.0
            setp('search')
            return {'vx': 0.0, 'wz': TURN * mem['dir'],
                    'head_down': sweep(), 'kick': None}
        return {'vx': -0.3, 'wz': 0.0, 'head_down': track_head(bf),
                'kick': None}

    return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.4, 'kick': None}
