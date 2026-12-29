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
        mem['stops'] = [0.125, 0.095, 0.155]

    # Commands are ignored during a kick; just hold.
    if obs['kicking']:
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
        mem['t0'] = t

    TURN = 1.3  # must be this large to rotate in place (0.8 did nothing)

    def track_head(fwd):
        # keep a ground ball (camera ~0.21 m up) in view
        return clamp(math.atan2(0.21, max(fwd, 0.14)), 0.0, 0.6)

    def sweep_head():
        return clamp(0.37 + 0.18 * math.sin(t * 0.9), 0.18, 0.55)

    # ---------------- SEARCH ----------------
    if phase == 'search':
        if vis and have and bf < 1.15:
            if mem['foot'] is None:
                mem['foot'] = 'left' if bl >= 0 else 'right'
            setp('go')
            return {'vx': 0.0, 'wz': 0.0, 'head_down': track_head(bf),
                    'kick': None}
        return {'vx': 0.0, 'wz': TURN * mem['dir'],
                'head_down': sweep_head(), 'kick': None}

    # Never had any fix -> keep searching.
    if not have:
        setp('search')
        return {'vx': 0.0, 'wz': TURN * mem['dir'],
                'head_down': sweep_head(), 'kick': None}

    foot = mem['foot'] or ('left' if bl >= 0 else 'right')
    mem['foot'] = foot
    tbl = 0.045 if foot == 'left' else -0.045
    stop = mem['stops'][mem['kicks'] % len(mem['stops'])]

    # ---------------- GO (approach, then blind final on odometry) ----------
    if phase == 'go':
        # Close enough: stop and set up the kick.
        if bf <= stop:
            setp('settle')
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

        far = bf > 0.30  # beyond ~0.30 m the camera can still see the ball
        # Lost it while still far away -> re-acquire (don't thrash).
        if far and (not vis) and (age is not None and age > 2.5):
            setp('search')
            return {'vx': 0.0, 'wz': TURN * mem['dir'],
                    'head_down': sweep_head(), 'kick': None}

        bearing = math.atan2(bl, max(bf, 0.05))
        head = track_head(bf) if far else 0.0

        # Ball well off to the side: turn in place to face it.
        if far and abs(bearing) > 0.45:
            wz = TURN if bearing > 0 else -TURN
            return {'vx': 0.0, 'wz': wz, 'head_down': head, 'kick': None}

        # Walk straight at full speed while steering so the ball settles onto
        # the kicking foot (ball_left -> tbl). wz>0 (turn left) lowers ball_left.
        err = bl - tbl
        lim = 0.5 if bf < 0.22 else 0.8
        wz = clamp(8.0 * err, -lim, lim)
        return {'vx': 0.3, 'wz': wz, 'head_down': head, 'kick': None}

    # ---------------- SETTLE then KICK ----------------
    if phase == 'settle':
        if t - mem['t0'] < 1.0:
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
        # Ball clearly not in front of a foot -> don't waste the kick, back up.
        if abs(bl) > 0.12 or bf > 0.20 or bf < 0.02:
            setp('backup')
            return {'vx': -0.3, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
        mem['kicks'] = mem.get('kicks', 0) + 1
        setp('done')
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': foot}

    # ---------------- DONE (verify success, else retry) ----------------
    if phase == 'done':
        fresh = vis and (age is not None) and age < 0.8
        if fresh and (bf > 0.30 or spd > 0.12):
            # Ball sent away -> success. Stand still; don't risk a fall.
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
        if fresh and bf <= 0.30:
            # Whiffed, ball still close & visible -> back up to re-see it.
            setp('backup')
            return {'vx': -0.3, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
        # Give it a moment / sweep to decide.
        if t - mem['t0'] < 2.0:
            return {'vx': 0.0, 'wz': 0.0, 'head_down': sweep_head(),
                    'kick': None}
        # No far sighting -> assume whiff, back up and try again.
        setp('backup')
        return {'vx': -0.3, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    # ---------------- BACKUP (whiff recovery: retreat to re-see ball) ------
    if phase == 'backup':
        if vis and have and bf > 0.34:
            setp('go')
            return {'vx': 0.0, 'wz': 0.0, 'head_down': track_head(bf),
                    'kick': None}
        if t - mem['t0'] > 3.0:
            setp('search')
            return {'vx': 0.0, 'wz': TURN * mem['dir'],
                    'head_down': sweep_head(), 'kick': None}
        return {'vx': -0.3, 'wz': 0.0, 'head_down': track_head(bf),
                'kick': None}

    return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.4, 'kick': None}
