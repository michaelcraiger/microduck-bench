import math

def _sign(x):
    return 1.0 if x >= 0 else -1.0

def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)

def _angn(a):
    return math.atan2(math.sin(a), math.cos(a))

def act(obs, mem):
    t = obs.get('time_s', 0.0)
    bf = obs.get('ball_forward_m')
    bl = obs.get('ball_left_m')
    vis = obs.get('ball_visible', False)
    age = obs.get('ball_age_s')
    spd = obs.get('ball_speed_mps')
    kicking = obs.get('kicking', False)
    x = obs.get('x_m', 0.0)
    y = obs.get('y_m', 0.0)
    yaw = obs.get('yaw_rad', 0.0)

    mem.setdefault('phase', 'search')
    mem.setdefault('search_t0', t)
    STOP = {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    def search_cmd():
        mem['phase'] = 'search'
        mem.setdefault('search_t0', t)
        sweep = (0.20, 0.34, 0.48)[int((t - mem['search_t0']) / 1.5) % 3]
        return {'vx': 0.14, 'wz': 1.2, 'head_down': sweep, 'kick': None}

    # ---- during a kick, commands are ignored ----
    if kicking:
        mem['saw_kick'] = True
        return STOP

    ph = mem['phase']

    # ================= SEARCH =================
    if ph == 'search':
        if vis and bf is not None and math.hypot(bf, bl) < 1.5:
            mem['phase'] = 'approach'
            mem['prog_bf'] = bf
            mem['prog_t'] = t
            ph = 'approach'
        else:
            return search_cmd()

    # need a ball estimate (vision or odometry-carried) beyond here
    if bf is None:
        mem['search_t0'] = t
        return search_cmd()

    def head_for(fwd):
        if fwd > 0.50:
            return 0.22
        if fwd > 0.33:
            return 0.36
        return 0.46

    # ================= APPROACH =================
    if ph == 'approach':
        # only abandon when far AND stale (a close ball is beak-blocked, not gone)
        if (not vis) and age is not None and age > 4.0 and bf > 0.45:
            mem['search_t0'] = t
            return search_cmd()

        foot = 'left' if bl >= -0.02 else 'right'
        bl_tgt = 0.07 if foot == 'left' else -0.07
        aligned = abs(bl - bl_tgt) < 0.06
        fresh = vis or (age is not None and age < 1.0)

        enter = (fresh and 0.23 <= bf <= 0.42 and aligned) or \
                (bf < 0.23 and abs(bl - bl_tgt) < 0.09)

        if enter:
            # commit to a measured, odometry-metered final step
            mem['phase'] = 'advance'
            mem['foot'] = foot
            mem['adv_x0'] = x
            mem['adv_y0'] = y
            mem['adv_yaw0'] = yaw
            mem['adv_target'] = _clamp(bf - 0.19, 0.04, 0.28)
            mem['adv_t0'] = t
            ph = 'advance'
        else:
            # arrived but lateral is wrong -> back off and re-aim
            if bf < 0.16 and not aligned:
                mem['phase'] = 'backup'
                mem['backup_t0'] = t
                return {'vx': -0.18, 'wz': 0.0, 'head_down': 0.40, 'kick': None}

            herr = math.atan2(bl - bl_tgt, max(bf, 0.12))
            wz = _clamp(1.8 * herr, -1.2, 1.2)
            if abs(herr) <= 0.06:
                wz = 0.0
            elif abs(wz) < 0.30:
                wz = 0.30 * _sign(wz)

            if abs(herr) > 0.6:
                vx = 0.16              # mostly turn, keep gait engaged
            elif bf > 0.55:
                vx = 0.28
            elif bf > 0.40:
                vx = 0.24
            elif bf > 0.33:
                vx = 0.20
            else:
                vx = 0.17              # stay above the forward dead-zone

            # stall detection: if not getting closer, drive harder
            if bf < mem.get('prog_bf', bf) - 0.02:
                mem['prog_bf'] = bf
                mem['prog_t'] = t
            elif t - mem.get('prog_t', t) > 3.0 and bf > 0.25:
                vx = max(vx, 0.26)

            return {'vx': vx, 'wz': _clamp(wz, -1.5, 1.5),
                    'head_down': head_for(bf), 'kick': None}

    # ================= BACKUP =================
    if ph == 'backup':
        foot = mem.get('foot', 'left' if bl >= -0.02 else 'right')
        bl_tgt = 0.07 if foot == 'left' else -0.07
        if bf > 0.34 or (t - mem.get('backup_t0', t)) > 4.0:
            mem['phase'] = 'approach'
            mem['prog_bf'] = bf
            mem['prog_t'] = t
            return STOP
        herr = math.atan2(bl - bl_tgt, max(bf, 0.20))
        wz = _clamp(1.4 * herr, -0.7, 0.7)
        if abs(herr) > 0.06 and abs(wz) < 0.28:
            wz = 0.28 * _sign(wz)
        return {'vx': -0.18, 'wz': wz, 'head_down': 0.40, 'kick': None}

    # ================= ADVANCE (metered blind final step) =================
    if ph == 'advance':
        foot = mem['foot']
        bl_tgt = 0.07 if foot == 'left' else -0.07
        traveled = math.hypot(x - mem['adv_x0'], y - mem['adv_y0'])

        # a clearly-wrong fresh detection -> re-approach
        if vis and bf is not None and bf > 0.50:
            mem['phase'] = 'approach'
            mem['prog_bf'] = bf
            mem['prog_t'] = t
            return STOP

        close_sight = (vis and bf is not None and bf <= 0.16)
        done = (traveled >= mem['adv_target']) or close_sight or \
               (t - mem['adv_t0'] > 4.0)
        if done:
            mem['phase'] = 'settle'
            mem['settle_t0'] = t
            mem['saw_kick'] = False
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

        # steer: follow ball if visible, else hold the entry heading
        if vis and bf is not None:
            herr = math.atan2(bl - bl_tgt, max(bf, 0.12))
        else:
            herr = _angn(mem['adv_yaw0'] - yaw)
        wz = _clamp(1.2 * herr, -0.5, 0.5)
        if abs(herr) <= 0.05:
            wz = 0.0
        return {'vx': 0.20, 'wz': wz, 'head_down': 0.44, 'kick': None}

    # ================= SETTLE -> KICK =================
    if ph == 'settle':
        foot = mem['foot']
        if vis and bf is not None:
            bl_tgt = 0.07 if foot == 'left' else -0.07
            if bf > 0.30 or bf < 0.0 or abs(bl - bl_tgt) > 0.14:
                mem['phase'] = 'approach'
                mem['prog_bf'] = bf
                mem['prog_t'] = t
                return STOP
        # the kick only counts if the ball is still at contact
        if spd is not None and spd > 0.08:
            mem['settle_t0'] = t
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}
        if t - mem['settle_t0'] >= 0.6:
            mem['phase'] = 'kickwait'
            mem['kick_t'] = t
            mem['saw_kick'] = False
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': foot}
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    # ================= WAIT FOR KICK, THEN RETRY =================
    if ph == 'kickwait':
        if mem.get('saw_kick', False) or (t - mem.get('kick_t', t) > 1.8):
            for k in ('foot', 'adv_x0', 'adv_y0', 'adv_yaw0', 'adv_target',
                      'adv_t0', 'settle_t0', 'saw_kick'):
                mem.pop(k, None)
            mem['search_t0'] = t
            return search_cmd()
        return STOP

    return STOP
