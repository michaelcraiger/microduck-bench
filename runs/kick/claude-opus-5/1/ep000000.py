import math

CAM_H = 0.20          # approx camera height (m)
L_TGT = 0.050         # desired lateral ball offset at kick (magnitude)
F_LO, F_HI = 0.055, 0.115     # acceptable forward window at kick
L_LO, L_HI = 0.015, 0.085     # acceptable lateral window (magnitude)
F_STOP = 0.125        # command stop here; robot coasts into the window


def _clamp(v, lo, hi):
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def _head_for(d):
    """Point the camera a bit below the ball so the beak doesn't hide it."""
    if d is None:
        return 0.42
    return _clamp(math.atan2(CAM_H, max(d, 0.12)) + 0.08, 0.15, 0.6)


def _out(mem, vx, wz, head, kick=None):
    vx = _clamp(vx, -0.3, 0.3)
    wz = _clamp(wz, -1.5, 1.5)
    pv = mem.get('vx_cmd', 0.0)
    pw = mem.get('wz_cmd', 0.0)
    vx = _clamp(vx, pv - 0.12, pv + 0.12)      # rate limit -> don't fall
    wz = _clamp(wz, pw - 0.55, pw + 0.55)
    mem['vx_cmd'] = vx
    mem['wz_cmd'] = wz
    return {'vx': vx, 'wz': wz, 'head_down': _clamp(head, 0.0, 0.6), 'kick': kick}


def _stand(mem, head=0.3):
    return _out(mem, 0.0, 0.0, head)


def act(obs, mem):
    # ---------------- observations ----------------
    t = obs.get('time_s')
    if t is None:
        t = mem.get('t_fake', 0.0) + 0.2
    mem['t_fake'] = t

    vis = bool(obs.get('ball_visible'))
    f = obs.get('ball_forward_m')
    l = obs.get('ball_left_m')
    age = obs.get('ball_age_s')
    spd = obs.get('ball_speed_mps')
    x = obs.get('x_m') or 0.0
    y = obs.get('y_m') or 0.0
    yaw = obs.get('yaw_rad') or 0.0
    kicking = bool(obs.get('kicking'))
    head_now = obs.get('head_down')
    if head_now is None:
        head_now = 0.0

    if vis:
        age_eff = 0.0
    elif age is None:
        age_eff = 99.0
    else:
        age_eff = age

    have = (f is not None) and (l is not None)
    d = math.hypot(f, l) if have else None
    bearing = math.atan2(l, f) if have else 0.0
    fresh = have and age_eff < 0.7

    # ---------------- init ----------------
    if 'phase' not in mem:
        mem['phase'] = 'search'
        mem['phase_t0'] = t
        mem['spin'] = 1.0
        mem['foot'] = 'left'
        mem['sgn'] = 1.0
        mem['foot_locked'] = False
        mem['close_seen'] = False
        mem['pre_ball'] = None
        mem['ball_w'] = None
        mem['kicks'] = 0
        mem['creeps'] = 0
        mem['saw_kicking'] = False
        mem['vx_cmd'] = 0.0
        mem['wz_cmd'] = 0.0

    def go(p):
        mem['phase'] = p
        mem['phase_t0'] = t

    ph = mem['phase']
    el = t - mem['phase_t0']

    # world-frame ball estimate (for post-kick displacement check)
    if fresh:
        mem['ball_w'] = (x + f * math.cos(yaw) - l * math.sin(yaw),
                         y + f * math.sin(yaw) + l * math.cos(yaw))
        if d is not None and d < 0.50:
            mem['close_seen'] = True

    # ---------------- kick in progress ----------------
    if kicking:
        mem['saw_kicking'] = True
        mem['vx_cmd'] = 0.0
        mem['wz_cmd'] = 0.0
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    # ---------------- global time safety ----------------
    if t > 56.5 and ph not in ('done',):
        if ph != 'settle' or mem['kicks'] > 0:
            go('done')
            ph = 'done'

    # ================= SEARCH =================
    if ph == 'search':
        if el < 0.05:
            if have and age_eff < 20.0:
                mem['spin'] = 1.0 if bearing >= 0.0 else -1.0
        if have and age_eff < 1.2:
            mem['creeps'] = 0
            if not mem['foot_locked'] and d is not None and d < 0.75:
                mem['foot'] = 'left' if l >= -0.02 else 'right'
                mem['sgn'] = 1.0 if mem['foot'] == 'left' else -1.0
                mem['foot_locked'] = True
            go('approach')
            return _out(mem, 0.0, 0.0, _head_for(d))
        if el > 30.0:
            go('backoff')
            return _out(mem, -0.1, 0.0, 0.42)
        head = (0.42, 0.30, 0.55)[int(el / 9.0) % 3]
        return _out(mem, 0.0, 0.75 * mem['spin'], head)

    # ================= BACK OFF (gain distance, then search) =================
    if ph == 'backoff':
        if el > 2.6:
            go('search')
            return _out(mem, 0.0, 0.0, 0.42)
        return _out(mem, -0.18, 0.0, 0.45)

    # ================= APPROACH =================
    if ph == 'approach':
        if not have:
            go('search')
            return _out(mem, 0.0, 0.0, 0.42)
        if age_eff > 5.0 and d > 0.55:
            go('search')
            return _out(mem, 0.0, 0.0, 0.42)

        if not mem['foot_locked'] and d < 0.75:
            mem['foot'] = 'left' if l >= -0.02 else 'right'
            mem['sgn'] = 1.0 if mem['foot'] == 'left' else -1.0
            mem['foot_locked'] = True
        sgn = mem['sgn']

        # big heading error -> turn in place
        if abs(bearing) > 0.6:
            wz = _clamp(1.1 * bearing, -1.1, 1.1)
            if abs(wz) < 0.35:
                wz = 0.35 if bearing > 0 else -0.35
            return _out(mem, 0.0, wz, _head_for(d))

        # steer at a virtual point offset L_TGT to the kicking side of the ball
        lat_goal = L_TGT * sgn
        aim = math.atan2(l - lat_goal, max(f, 0.08))
        wz = _clamp(1.3 * aim, -0.8, 0.8)
        if abs(wz) < 0.12:
            wz = 0.0

        if d > 0.55:
            vx = 0.28
        elif d > 0.32:
            vx = 0.20
        else:
            vx = 0.14
        vx *= max(0.4, 1.0 - 0.9 * abs(wz))

        if d < 0.26 and (mem['close_seen'] or d < 0.22):
            go('final')
            return _out(mem, 0.13, 0.0, _head_for(d))
        return _out(mem, vx, wz, _head_for(d))

    # ================= FINAL (blind, slow, straight) =================
    if ph == 'final':
        if not have:
            go('search')
            return _out(mem, 0.0, 0.0, 0.42)
        sgn = mem['sgn']
        if f <= F_STOP or el > 9.0:
            go('settle')
            return _stand(mem, 0.0)
        lat_err = l - L_TGT * sgn
        wz = 0.0
        if abs(lat_err) > 0.03:
            wz = _clamp(0.9 * math.atan2(lat_err, max(f, 0.06)), -0.3, 0.3)
            if abs(wz) < 0.13:
                wz = 0.0
        return _out(mem, 0.12, wz, _head_for(d))

    # ================= CREEP (small forward nudge) =================
    if ph == 'creep':
        if el > 0.7 or (have and f <= F_HI):
            go('settle')
            return _stand(mem, 0.0)
        return _out(mem, 0.12, 0.0, 0.0)

    if ph == 'backnudge':
        if el > 0.7:
            go('settle')
            return _stand(mem, 0.0)
        return _out(mem, -0.12, 0.0, 0.0)

    # ================= SETTLE then KICK =================
    if ph == 'settle':
        if el < 1.3 or (head_now > 0.08 and el < 2.6) or abs(mem['vx_cmd']) > 0.01:
            return _stand(mem, 0.0)
        if not have:
            go('search')
            return _out(mem, 0.0, 0.0, 0.42)
        sgn = mem['sgn']
        lat = l * sgn
        # lateral badly wrong -> back off and re-approach
        if (lat < -0.02 or lat > 0.13 or abs(f) > 0.30) and mem['creeps'] < 6 and t < 48.0:
            mem['creeps'] += 1
            mem['close_seen'] = False
            go('backoff')
            return _out(mem, -0.1, 0.0, 0.42)
        if f > F_HI and mem['creeps'] < 7:
            mem['creeps'] += 1
            go('creep')
            return _out(mem, 0.1, 0.0, 0.0)
        if f < F_LO and mem['creeps'] < 7:
            mem['creeps'] += 1
            go('backnudge')
            return _out(mem, -0.1, 0.0, 0.0)
        # fire
        mem['pre_ball'] = mem.get('ball_w')
        mem['kicks'] += 1
        mem['saw_kicking'] = False
        mem['creeps'] = 0
        go('kick')
        mem['vx_cmd'] = 0.0
        mem['wz_cmd'] = 0.0
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': mem['foot']}

    # ================= KICK WAIT =================
    if ph == 'kick':
        if mem['saw_kicking']:
            mem['close_seen'] = False
            go('assess')
            return _stand(mem, 0.35)
        if el > 1.4:
            mem['saw_kicking'] = False
            mem['phase_t0'] = t
            return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': mem['foot']}
        return {'vx': 0.0, 'wz': 0.0, 'head_down': 0.0, 'kick': None}

    # ================= ASSESS =================
    if ph == 'assess':
        pb = mem.get('pre_ball')
        if fresh and pb is not None:
            bw = mem['ball_w']
            disp = math.hypot(bw[0] - pb[0], bw[1] - pb[1])
            moving = (spd is not None and spd > 0.12)
            if disp >= 0.35 or (disp >= 0.28 and t > 40.0):
                go('done')
                return _stand(mem, 0.3)
            if not moving and el > 2.0 and t < 48.0:
                mem['foot_locked'] = False
                mem['close_seen'] = False
                go('approach')
                return _out(mem, 0.0, 0.0, _head_for(d))
        if t > 49.0:
            go('done')
            return _stand(mem, 0.3)
        if el > 11.0:
            mem['close_seen'] = False
            go('backoff')
            return _out(mem, -0.1, 0.0, 0.42)
        if el < 2.0:
            return _stand(mem, 0.33)
        head = 0.30 if int((el - 2.0) / 5.0) % 2 == 0 else 0.48
        return _out(mem, 0.0, 0.6 * mem['spin'], head)

    # ================= DONE =================
    return _stand(mem, 0.3)
