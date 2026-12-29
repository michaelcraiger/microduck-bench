import math


def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def eff(w, dead=0.30):
    # The gait ignores very small commands; bump nonzero commands up to a
    # value that actually produces motion.
    if w == 0.0:
        return 0.0
    if abs(w) < dead:
        return dead if w > 0 else -dead
    return w


def act(obs, mem):
    t = obs['time_s']

    if 'phase' not in mem:
        mem['phase'] = 'search'
        mem['t_enter'] = t
        mem['search_dir'] = 1.0
        mem['foot'] = None

    phase = mem['phase']
    vis = obs['ball_visible']
    bf = obs['ball_forward_m']
    bl = obs['ball_left_m']
    age = obs['ball_age_s']
    kicking = obs['kicking']
    bspeed = obs['ball_speed_mps'] or 0.0

    # Sim ignores commands during a kick; just hold.
    if kicking:
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    def set_phase(p):
        mem['phase'] = p
        mem['t_enter'] = t

    have = bf is not None
    if have:
        dist = math.hypot(bf, bl)
        bearing = math.atan2(bl, bf)
        # head angle that keeps a ground ball (camera ~0.21 m up) in view
        track_head = clamp(math.atan2(0.21, max(dist, 0.05)), 0.0, 0.6)
    else:
        dist = None
        bearing = 0.0
        track_head = 0.35

    # ---------------- SEARCH ----------------
    if phase == 'search':
        head = clamp(0.30 + 0.22 * math.sin(t * 1.3), 0.08, 0.58)
        if have and not vis:
            wz = eff(clamp(1.2 * bearing, -0.8, 0.8))
        else:
            wz = 0.5 * mem['search_dir']
        if vis and have:
            set_phase('approach')
        return {'vx': 0.0, 'wz': wz, 'head_down': head, 'kick': None}

    # Lost the fix completely -> search again.
    if not have:
        set_phase('search')
        return {'vx': 0.0, 'wz': 0.5 * mem['search_dir'],
                'head_down': 0.35, 'kick': None}

    # ---------------- APPROACH ----------------
    if phase == 'approach':
        # Re-acquire if the sighting got very stale while still far.
        if age is not None and age > 2.5 and dist > 0.25:
            set_phase('search')
            return {'vx': 0.0, 'wz': 0.5 * mem['search_dir'],
                    'head_down': 0.35, 'kick': None}

        if abs(bearing) > 0.18:
            wz = eff(clamp(1.3 * bearing, -0.9, 0.9))
            vx = 0.0
        else:
            wz = clamp(1.3 * bearing, -0.5, 0.5)
            vx = clamp(0.35 * (dist - 0.17) + 0.10, 0.0, 0.3)

        if dist < 0.20:
            mem['foot'] = 'left' if bl >= 0 else 'right'
            set_phase('align')
        return {'vx': vx, 'wz': wz, 'head_down': track_head, 'kick': None}

    # Kicking-foot target windows.
    foot = mem.get('foot') or ('left' if bl >= 0 else 'right')
    mem['foot'] = foot
    if foot == 'left':
        tlat = 0.043
        lat_ok = 0.020 <= bl <= 0.065
        lat_ok_loose = 0.012 <= bl <= 0.072
    else:
        tlat = -0.043
        lat_ok = -0.065 <= bl <= -0.020
        lat_ok_loose = -0.072 <= bl <= -0.012
    fwd_ok = 0.060 <= bf <= 0.100
    fwd_ok_loose = 0.050 <= bf <= 0.108

    # ---------------- ALIGN (final feedback) ----------------
    if phase == 'align':
        # In the sweet spot -> stop and prepare to kick.
        if lat_ok and fwd_ok:
            set_phase('settle')
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

        # Running out of time: take the shot if it is close to good.
        if t > 52.0 and bf < 0.13 and lat_ok_loose:
            set_phase('settle')
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

        berr = bl - tlat   # >0: ball too far left -> turn left (+wz)
        ferr = bf - tfwd if (tfwd := 0.080) else 0.0

        # Overshot into/past the ball: back off a little.
        if bf < 0.050:
            return {'vx': -0.12, 'wz': eff(clamp(6.0 * berr, -0.4, 0.4), 0.26),
                    'head_down': track_head, 'kick': None}

        # Set lateral offset first (turn), then creep straight in.
        if abs(berr) > 0.015:
            wz = eff(clamp(9.0 * berr, -0.7, 0.7), 0.30)
            vx = 0.0
        else:
            wz = clamp(6.0 * berr, -0.25, 0.25)
            vx = 0.12 if ferr > 0.012 else 0.0
        return {'vx': vx, 'wz': wz, 'head_down': track_head, 'kick': None}

    # ---------------- SETTLE then KICK ----------------
    if phase == 'settle':
        # Hold still with a level head for a moment, then verify and kick.
        if t - mem['t_enter'] < 1.2:
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
        still = bspeed < 0.02
        if lat_ok_loose and fwd_ok_loose and still:
            mem['phase'] = 'done'
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': foot}
        # Drifted or the ball moved: realign.
        set_phase('align')
        return {'vx': 0.0, 'wz': 0.0, 'head_down': track_head, 'kick': None}

    # ---------------- DONE ----------------
    if phase == 'done':
        if dist > 0.20:
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
        # Kick didn't send it away; try again.
        set_phase('approach')
        return {'vx': 0.0, 'wz': 0.0, 'head_down': track_head, 'kick': None}

    return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.35, 'kick': None}
