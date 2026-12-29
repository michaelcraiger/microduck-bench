import math

def act(obs, mem):
    t = obs['time_s']

    if 'init' not in mem:
        mem['init'] = True
        mem['zone_frames'] = 0
        mem['kick_foot'] = None
        mem['lost_close_t'] = None
        mem['approach_start_t'] = None

    if obs.get('kicking'):
        mem['zone_frames'] = 0
        mem['kick_foot'] = None
        mem['lost_close_t'] = None
        mem['approach_start_t'] = None
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    bf = obs.get('ball_forward_m')
    bl = obs.get('ball_left_m')
    age = obs.get('ball_age_s')
    hd_curr = obs.get('head_down', 0.0)

    # Never seen the ball: spin and look around
    if bf is None:
        return {'vx': 0.0, 'wz': 1.3, 'head_down': 0.28, 'kick': None}

    dist = math.hypot(bf, bl)
    bearing = math.atan2(bl, bf) if dist > 1e-4 else 0.0

    # Odometry badly stale: stop, raise head some, slow spin to re-acquire
    if age is not None and age > 5.0:
        return {'vx': 0.0, 'wz': 1.1, 'head_down': 0.25, 'kick': None}
    # Lost it while supposedly close: don't move (beak blocks view). Just
    # hold still, raise head slightly, wait for re-sighting.
    if age is not None and age > 1.6 and dist < 0.28:
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.30, 'kick': None}

    # Generous kick-zone test (wider than spec to absorb odometry drift)
    kick_side = None
    if 0.035 <= bf <= 0.135:
        if 0.010 <= bl <= 0.080:
            kick_side = 'left'
        elif -0.080 <= bl <= -0.010:
            kick_side = 'right'

    # Lock in kicking foot once we commit to a side at close range
    if dist < 0.28 and mem['kick_foot'] is None:
        mem['kick_foot'] = 'left' if bl >= 0 else 'right'
    elif dist > 0.50:
        mem['kick_foot'] = None
    foot = mem['kick_foot'] or ('left' if bl >= 0 else 'right')

    if kick_side is not None:
        mem['zone_frames'] += 1
        # Settle 2 frames (0.4 s) at stop with level head, then kick
        if mem['zone_frames'] >= 2 and hd_curr < 0.12:
            mem['zone_frames'] = 0
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': kick_side}
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
    else:
        mem['zone_frames'] = 0

    # Where the trunk should be so ball lands in kick zone
    off_f = 0.08
    off_l = 0.038 if foot == 'left' else -0.038
    tx = bf - off_f
    ty = bl - off_l
    tbear = math.atan2(ty, tx) if (tx*tx + ty*ty) > 2.5e-5 else 0.0

    # Head tilt — keep head low to see ball, but go level at very close range
    if dist > 0.55:
        head_down = 0.18
    elif dist > 0.38:
        head_down = 0.28
    elif dist > 0.25:
        head_down = 0.38
    elif dist > 0.17:
        head_down = 0.30
    else:
        head_down = 0.0  # prep for kick

    if dist > 0.38:
        # Far: beeline toward the ball
        ab = abs(bearing)
        if ab > 0.8:
            vx, wz = 0.0, (1.3 if bearing > 0 else -1.3)
        elif ab > 0.35:
            vx, wz = 0.10, 2.2 * bearing
        else:
            vx, wz = 0.28, 1.6 * bearing
    elif dist > 0.22:
        # Medium: aim for the kick-zone target point
        ab = abs(tbear)
        if ab > 0.55:
            vx, wz = 0.02, (1.1 if tbear > 0 else -1.1)
        elif ab > 0.25:
            vx, wz = 0.07, 2.0 * tbear
        else:
            vx, wz = 0.12, 1.6 * tbear
    else:
        # Close: don't bump the ball. Tiny commands only.
        bf_err = bf - off_f
        bl_err = bl - off_l
        if bf > 0.14:
            # Slightly too far forward; small step unless badly misaligned
            if abs(bl_err) > 0.05:
                vx, wz = 0.0, max(-0.5, min(0.5, 3.5 * bl_err))
            else:
                vx, wz = 0.04, 1.8 * bl_err
        elif bf < 0.02:
            vx, wz = -0.06, 0.0
        else:
            # In the forward sweet spot but not in kick zone: fix side
            if abs(bl_err) > 0.012:
                vx, wz = 0.0, max(-0.4, min(0.4, 4.0 * bl_err))
            else:
                vx, wz = 0.0, 0.0  # should trigger kick zone next frame

    vx = max(-0.3, min(0.3, vx))
    wz = max(-1.5, min(1.5, wz))
    return {'vx': vx, 'wz': wz, 'head_down': head_down, 'kick': None}
