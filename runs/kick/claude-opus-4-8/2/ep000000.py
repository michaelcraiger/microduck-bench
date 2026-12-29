import math

def _sign(x):
    return 1.0 if x >= 0 else -1.0

def _floor(v, f):
    # ensure a command is either ~0 or at least magnitude f (gait dead-zone)
    if v == 0.0:
        return 0.0
    if abs(v) < f:
        return f * _sign(v)
    return v

def _clamp(v, lo, hi):
    return lo if v < hi and v < lo else (hi if v > hi else v)

def act(obs, mem):
    t = obs.get('time_s', 0.0)
    bf = obs.get('ball_forward_m')
    bl = obs.get('ball_left_m')
    vis = obs.get('ball_visible', False)
    age = obs.get('ball_age_s')
    spd = obs.get('ball_speed_mps')

    mem.setdefault('state', 'search')
    st = mem['state']

    stand = {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    # During a kick, commands are ignored; just hold.
    if obs.get('kicking', False):
        mem['was_kicking'] = True
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    # Kick just finished -> evaluate result.
    if mem.get('was_kicking', False):
        mem['was_kicking'] = False
        moved = (spd is not None and spd > 0.05) or (bf is not None and bf > 0.20) or (not vis)
        if moved:
            mem['state'] = 'done'
        else:
            mem['state'] = 'search'
            mem['search_t0'] = t
        st = mem['state']

    if st == 'done':
        return stand

    # -------- SEARCH --------
    if st == 'search':
        if vis and bf is not None:
            mem['state'] = 'approach'
        else:
            # turn in place scanning, slight head down
            return {'vx': 0.0, 'wz': 0.6, 'head_down': 0.35, 'kick': None}

    # From here we rely on ball position (vision or odometry-carried).
    if bf is None:
        mem['state'] = 'search'
        return {'vx': 0.0, 'wz': 0.6, 'head_down': 0.35, 'kick': None}

    d = math.hypot(bf, bl)

    # If the ball has started moving (we bumped it or it rolled), let it settle.
    if spd is not None and spd > 0.12 and mem['state'] in ('align', 'approach'):
        mem['state'] = 'approach'
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.35, 'kick': None}

    # head tilt based on distance (closer -> look further down, capped)
    def head_for(dist):
        if dist > 0.40:
            return 0.30
        if dist > 0.22:
            return 0.45
        return 0.55

    # -------- APPROACH --------
    if mem['state'] == 'approach':
        # re-search if lost too long and still far
        if (age is not None and age > 6.0 and not vis and d > 0.30):
            mem['state'] = 'search'
            mem['search_t0'] = t
            return {'vx': 0.0, 'wz': 0.6, 'head_down': 0.35, 'kick': None}

        if d < 0.22:
            mem['foot'] = 'left' if bl >= 0 else 'right'
            mem['state'] = 'align'
        else:
            herr = math.atan2(bl, bf)
            wz = _clamp(1.6 * herr, -1.0, 1.0)
            wz = _floor(wz, 0.35) if abs(herr) > 0.12 else 0.0
            if abs(herr) < 0.30:
                if d > 0.40:
                    vx = 0.28
                elif d > 0.25:
                    vx = 0.18
                else:
                    vx = 0.12
            elif abs(herr) < 0.70:
                vx = 0.10
            else:
                vx = 0.0
            return {'vx': vx, 'wz': wz, 'head_down': head_for(d), 'kick': None}

    # -------- ALIGN --------
    if mem['state'] == 'align':
        foot = mem.get('foot', 'left')
        sd = 0.045 if foot == 'left' else -0.045

        # window check (obs frame)
        if foot == 'left':
            side_ok = 0.02 <= bl <= 0.07
        else:
            side_ok = -0.07 <= bl <= -0.02
        fwd_ok = 0.06 <= bf <= 0.11

        if fwd_ok and side_ok:
            mem['state'] = 'settle'
            mem['settle_t0'] = t
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

        # if we drifted far, go back to coarse approach
        if d > 0.26:
            mem['state'] = 'approach'
            return {'vx': 0.0, 'wz': 0.0, 'head_down': head_for(d), 'kick': None}

        # lateral servo via turning (ccw/+wz reduces ball_left)
        es = bl - sd
        wz = _clamp(3.0 * es, -0.7, 0.7)
        wz = _floor(wz, 0.30) if abs(es) > 0.015 else 0.0

        # forward control: stop if in fwd band, creep if too far, back up if too close
        if bf > 0.11:
            vx = 0.11
        elif bf < 0.055:
            vx = -0.10
        else:
            vx = 0.0

        # if forward is fine but side is off, don't creep (just turn)
        return {'vx': vx, 'wz': wz, 'head_down': 0.45, 'kick': None}

    # -------- SETTLE then KICK --------
    if mem['state'] == 'settle':
        foot = mem.get('foot', 'left')
        if foot == 'left':
            side_ok = 0.02 <= bl <= 0.07
        else:
            side_ok = -0.07 <= bl <= -0.02
        fwd_ok = 0.06 <= bf <= 0.11

        # if drifted out of window while settling, realign
        if not (fwd_ok and side_ok):
            mem['state'] = 'align'
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.45, 'kick': None}

        if t - mem.get('settle_t0', t) >= 1.4:
            mem['was_kicking'] = True
            mem['state'] = 'kick_wait'
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': foot}
        # keep still, head level
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    if mem['state'] == 'kick_wait':
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    return stand
