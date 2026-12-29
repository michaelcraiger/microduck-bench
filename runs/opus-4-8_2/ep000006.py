import math

def _sign(x):
    return 1.0 if x >= 0 else -1.0

def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)

def act(obs, mem):
    t = obs.get('time_s', 0.0)
    bf = obs.get('ball_forward_m')
    bl = obs.get('ball_left_m')
    vis = obs.get('ball_visible', False)
    age = obs.get('ball_age_s')
    spd = obs.get('ball_speed_mps')
    kicking = obs.get('kicking', False)

    mem.setdefault('state', 'search')
    mem.setdefault('search_t0', t)
    STOP = {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    # ---- during kick: commands ignored ----
    if kicking:
        mem['was_kicking'] = True
        return STOP

    # ---- kick just finished: retry loop (sim ends on success) ----
    if mem.get('was_kicking', False):
        mem['was_kicking'] = False
        mem['state'] = 'search'
        mem['search_t0'] = t
        mem.pop('close_t0', None)
        return {'vx': 0.13, 'wz': 1.4, 'head_down': 0.35, 'kick': None}

    st = mem['state']

    # ================= SEARCH =================
    if st == 'search':
        if vis and bf is not None and math.hypot(bf, bl) < 1.2:
            mem['foot'] = 'left' if bl >= 0.0 else 'right'
            mem['state'] = 'approach'
            mem.pop('close_t0', None)
            st = 'approach'
        else:
            ph = int((t - mem['search_t0']) / 1.6) % 3
            head = (0.20, 0.35, 0.50)[ph]
            # forward + turn: pure in-place turning barely moves the gait
            return {'vx': 0.13, 'wz': 1.4, 'head_down': head, 'kick': None}

    # Need a ball estimate (vision or odometry-carried) beyond here.
    if bf is None:
        mem['state'] = 'search'
        mem['search_t0'] = t
        return {'vx': 0.13, 'wz': 1.4, 'head_down': 0.30, 'kick': None}

    d = math.hypot(bf, bl)
    foot = mem.get('foot', 'left')

    # Allow re-choosing the foot only while still far.
    if d > 0.35:
        if bl > 0.06:
            foot = 'left'
        elif bl < -0.06:
            foot = 'right'
        mem['foot'] = foot

    des_bl = 0.045 if foot == 'left' else -0.045

    # Kick-ready window in TRUNK frame (ball at foot contact reads ~0.15-0.20 fwd).
    def ready():
        if foot == 'left':
            s_ok = -0.015 <= bl <= 0.12
        else:
            s_ok = -0.12 <= bl <= 0.015
        f_ok = 0.13 <= bf <= 0.24
        return s_ok and f_ok

    # time-pressure / stuck-close fallback
    if bf < 0.27:
        mem.setdefault('close_t0', t)
    else:
        mem.pop('close_t0', None)
    stuck_close = ('close_t0' in mem) and (t - mem['close_t0'] > 6.0)
    time_pressed = (t > 45.0 and bf < 0.30 and abs(bl) < 0.16)

    # ================= APPROACH =================
    if st == 'approach':
        # lost and far -> search
        if (not vis) and age is not None and age > 5.0 and d > 0.32:
            mem['state'] = 'search'
            mem['search_t0'] = t
            return {'vx': 0.13, 'wz': 1.4, 'head_down': 0.30, 'kick': None}

        if (bf <= 0.24 and ready()) or stuck_close or time_pressed:
            mem['state'] = 'settle'
            mem['settle_t0'] = t
            return STOP

        # steer so the ball lands at the chosen foot's lateral offset
        ang = math.atan2(bl - des_bl, max(bf, 0.12))

        if d > 0.50:
            head = 0.22
        elif d > 0.30:
            head = 0.35
        else:
            head = 0.50

        if abs(ang) > 0.45:
            wz = _clamp(2.2 * ang, -1.3, 1.3)
            if abs(wz) < 0.5:
                wz = 0.5 * _sign(wz)
            vx = 0.11  # keep gait engaged so it actually turns
        else:
            if abs(ang) <= 0.05:
                wz = 0.0
            else:
                wz = _clamp(1.8 * ang, -1.0, 1.0)
                if abs(wz) < 0.35:
                    wz = 0.35 * _sign(wz)
            if bf > 0.50:
                vx = 0.27
            elif bf > 0.35:
                vx = 0.20
            elif bf > 0.27:
                vx = 0.15
            else:
                vx = 0.11
        return {'vx': _clamp(vx, -0.3, 0.3), 'wz': _clamp(wz, -1.5, 1.5),
                'head_down': head, 'kick': None}

    # ================= SETTLE -> KICK =================
    if st == 'settle':
        if bf > 0.30:
            mem['state'] = 'approach'
            return STOP
        if not ready() and not (stuck_close or time_pressed):
            mem['state'] = 'approach'
            return STOP

        waited = t - mem.get('settle_t0', t)
        ball_slow = (spd is None) or (spd < 0.05)
        force = stuck_close or time_pressed
        if waited >= 1.2 and (ball_slow or force):
            mem['was_kicking'] = True
            mem['state'] = 'kick_wait'
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': foot}
        # hold: stopped, head level, ready to kick
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    if st == 'kick_wait':
        return STOP

    return STOP
