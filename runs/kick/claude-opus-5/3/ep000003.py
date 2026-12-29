import math

HEADS = (0.33, 0.50, 0.18)
LAT_TARGETS = (0.045, 0.072, 0.028)
FWD_TARGETS = (0.082, 0.095, 0.066)

F_LO, F_HI = 0.052, 0.108
L_LO, L_HI = 0.016, 0.072


def _c(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _mm(v, m):
    """keep sign, enforce a minimum magnitude (the gait ignores tiny commands)"""
    if v == 0.0:
        return 0.0
    s = 1.0 if v > 0 else -1.0
    return s * max(abs(v), m)


def act(obs, mem):
    t = obs.get('time_s')
    if t is None:
        t = 0.0

    if 'st' not in mem:
        mem['st'] = 'search'
        mem['t0'] = t
        mem['stt'] = 0
        mem['tick'] = 0
        mem['head'] = 0.33
        mem['spin'] = 1.0
        mem['turn_vx'] = 0.15
        mem['turn_wz'] = 1.15
        mem['yaw_acc'] = 0.0
        mem['yaw_prev'] = None
        mem['yh'] = []
        mem['rev0'] = 0.0
        mem['hidx'] = 0
        mem['over'] = 0.055
        mem['turn_gain'] = 0.10
        mem['fwd_gain'] = 0.026
        mem['foot'] = None
        mem['lat_i'] = 0
        mem['fwd_i'] = 0
        mem['attempts'] = 0
        mem['pre'] = None
        mem['kick_t'] = -99.0
        mem['latfix_n'] = 0
        mem['redo'] = 0
        mem['adj_n'] = 0
        mem['pulse'] = None
        mem['appr_t'] = t
        mem['bf_cmd'] = 0.0
        mem['maxspd'] = 0.0

    mem['tick'] += 1
    mem['stt'] += 1
    elapsed = t - mem['t0']

    # ---------- odometry yaw unwrap -------------------------------------
    yaw = obs.get('yaw_rad')
    if yaw is None:
        yaw = 0.0
    if mem['yaw_prev'] is None:
        mem['yaw_prev'] = yaw
    dy = yaw - mem['yaw_prev']
    while dy > math.pi:
        dy -= 2.0 * math.pi
    while dy < -math.pi:
        dy += 2.0 * math.pi
    mem['yaw_acc'] += dy
    mem['yaw_prev'] = yaw
    mem['yh'].append((t, mem['yaw_acc']))
    while len(mem['yh']) > 12:
        mem['yh'].pop(0)

    def yaw_rate():
        h = mem['yh']
        if len(h) < 4:
            return 0.0
        t1, y1 = h[-1]
        for (t0_, y0_) in h:
            if t1 - t0_ <= 1.2:
                if t1 - t0_ < 0.3:
                    return 0.0
                return (y1 - y0_) / (t1 - t0_)
        return 0.0

    # ---------- ball ----------------------------------------------------
    bf = obs.get('ball_forward_m')
    bl = obs.get('ball_left_m')
    age = obs.get('ball_age_s')
    vis = bool(obs.get('ball_visible'))
    spd = obs.get('ball_speed_mps')
    if age is None:
        age = 99.0
    have = (bf is not None and bl is not None)
    d = math.hypot(bf, bl) if have else None
    bear = math.atan2(bl, bf) if have else 0.0
    if spd is not None and spd > mem['maxspd']:
        mem['maxspd'] = spd

    def out(vx, wz, head_t, kick=None):
        h = mem['head']
        h = h + _c(head_t - h, -0.26, 0.26)
        h = _c(h, 0.0, 0.6)
        mem['head'] = h
        return {'vx': _c(vx, -0.3, 0.3),
                'wz': _c(wz, -1.5, 1.5),
                'head_down': h,
                'kick': kick}

    def go(s):
        mem['st'] = s
        mem['stt'] = 0

    def head_for(dd):
        if dd is None:
            return 0.33
        if dd < 0.30:
            return 0.0
        return _c(math.atan2(0.19, max(dd, 0.08)) - 0.05, 0.05, 0.56)

    def world_ball():
        x = obs.get('x_m') or 0.0
        y = obs.get('y_m') or 0.0
        return (x + bf * math.cos(yaw) - bl * math.sin(yaw),
                y + bf * math.sin(yaw) + bl * math.cos(yaw))

    def moved_enough():
        if mem['pre'] is None or not have or age > 2.5:
            return False
        wx, wy = world_ball()
        return math.hypot(wx - mem['pre'][0], wy - mem['pre'][1]) >= 0.30

    def lat_tgt():
        return LAT_TARGETS[mem['lat_i'] % 3]

    def fwd_tgt():
        return FWD_TARGETS[mem['fwd_i'] % 3]

    def sgn_foot():
        return 1.0 if mem['foot'] != 'right' else -1.0

    def start_pulse(n, vx, wz, nxt, kind):
        mem['pulse'] = {'n': int(_c(n, 1, 6)), 'vx': vx, 'wz': wz,
                        'next': nxt, 'kind': kind,
                        'y0': mem['yaw_acc'],
                        'bf0': bf if have else 0.0}
        go('pulse')

    def reset_fine():
        mem['latfix_n'] = 0
        mem['redo'] = 0
        mem['adj_n'] = 0

    st = mem['st']

    # ---------- robot busy kicking --------------------------------------
    if obs.get('kicking'):
        if st not in ('kick_wait',):
            mem['kick_t'] = t
            go('kick_wait')
        return out(0.0, 0.0, 0.0)

    if st == 'done':
        return out(0.0, 0.0, 0.2)

    # ====================================================================
    # SEARCH: the gait only steps when a real forward command is given, so
    # every turn is an arc (vx > 0), never a pure spin in place.
    # ====================================================================
    if st == 'search':
        if have and (vis or age < 1.0):
            mem['appr_t'] = t
            reset_fine()
            go('approach')
            return out(0.14, 0.0, head_for(d))

        # adapt: if the arc is not actually producing yaw, push harder
        if mem['stt'] > 6 and mem['stt'] % 5 == 0:
            if abs(yaw_rate()) < 0.25:
                mem['turn_vx'] = min(0.24, mem['turn_vx'] + 0.025)
                mem['turn_wz'] = min(1.5, mem['turn_wz'] + 0.12)

        if abs(mem['yaw_acc'] - mem['rev0']) > 6.6:
            mem['rev0'] = mem['yaw_acc']
            mem['hidx'] += 1
            if mem['hidx'] > 2:
                mem['hidx'] = 0
                go('relocate')
                return out(0.26, 0.0, 0.33)

        hd = HEADS[mem['hidx'] % 3]
        return out(mem['turn_vx'], mem['spin'] * mem['turn_wz'], hd)

    # ---------- walk somewhere else, then search again -------------------
    if st == 'relocate':
        if have and (vis or age < 1.0):
            mem['appr_t'] = t
            reset_fine()
            go('approach')
            return out(0.14, 0.0, head_for(d))
        if mem['stt'] >= 13:
            mem['spin'] = -mem['spin']
            mem['rev0'] = mem['yaw_acc']
            mem['hidx'] = 0
            go('search')
            return out(mem['turn_vx'], mem['spin'] * mem['turn_wz'], 0.33)
        return out(0.26, 0.0, 0.33)

    # ====================================================================
    # APPROACH: drive at the ball while holding it on the kicking side.
    # bl is invariant under straight forward motion, so getting the lateral
    # offset right early and then driving straight is what lands the kick.
    # ====================================================================
    if st == 'approach':
        if not have:
            mem['rev0'] = mem['yaw_acc']
            mem['hidx'] = 0
            go('search')
            return out(mem['turn_vx'], mem['spin'] * mem['turn_wz'], 0.33)
        if moved_enough():
            go('done')
            return out(0.0, 0.0, 0.2)
        # estimate looks wrong: should be visible at this range
        if (age > 3.5 and d > 0.42) or (t - mem['appr_t']) > 25.0:
            mem['rev0'] = mem['yaw_acc']
            mem['hidx'] = 0
            mem['appr_t'] = t
            go('search')
            return out(mem['turn_vx'], mem['spin'] * mem['turn_wz'], 0.33)

        if mem['foot'] is None and d < 0.60:
            mem['foot'] = 'left' if bl >= -0.015 else 'right'
        sg = sgn_foot()

        if bf <= 0.27 and abs(bl) < 0.16 and bf > -0.05:
            go('prestop')
            return out(0.0, 0.0, 0.0)

        tb = math.atan2(lat_tgt() * sg, max(d, 0.08))
        e = bear - tb
        hd = head_for(d)
        if age > 1.5 and d > 0.33:
            hd = _c(hd + 0.10 * math.sin(mem['tick'] * 0.6), 0.05, 0.56)

        if abs(e) > 0.55:
            # big heading error: tight arc (needs forward speed to step)
            return out(0.13, _c(_mm(1.6 * e, 0.6), -1.4, 1.4), hd)

        if d > 0.55:
            vx = 0.28
        elif d > 0.36:
            vx = 0.22
        else:
            vx = 0.16
        wz = 1.8 * e
        wz = 0.0 if abs(e) < 0.035 else _c(_mm(wz, 0.28), -0.9, 0.9)
        return out(vx, wz, hd)

    # ---------- stop and let the gait settle before fine work ------------
    if st == 'prestop':
        if mem['stt'] >= 6:
            mem['latfix_n'] = 0
            go('lat_fix')
        return out(0.0, 0.0, 0.0)

    # ====================================================================
    # LAT_FIX: correct the sideways offset while still ~0.2 m away, where
    # a small turn gives the needed change and there is room to move.
    # ====================================================================
    if st == 'lat_fix':
        if not have:
            mem['rev0'] = mem['yaw_acc']
            go('search')
            return out(mem['turn_vx'], mem['spin'] * mem['turn_wz'], 0.33)
        if bf > 0.45:
            mem['appr_t'] = t
            go('approach')
            return out(0.16, 0.0, head_for(d))
        if mem['foot'] is None:
            mem['foot'] = 'left' if bl >= -0.015 else 'right'
        sg = sgn_foot()
        # ball drifted to the other side: switch feet instead of shuffling
        if bl * sg < -0.012:
            mem['foot'] = 'right' if mem['foot'] == 'left' else 'left'
            sg = sgn_foot()

        err = lat_tgt() * sg - bl
        if bf <= 0.14:
            go('settle2')
            mem['bf_cmd'] = bf
            return out(0.0, 0.0, 0.0)
        if abs(err) <= 0.013 or mem['latfix_n'] >= 4 or elapsed > 50.0:
            go('final_in')
            return out(0.13, 0.0, 0.0)

        theta = _c(-err / max(bf, 0.10), -0.8, 0.8)
        n = int(_c(round(abs(theta) / max(mem['turn_gain'], 0.02)), 1, 5))
        mem['latfix_n'] += 1
        wz = 0.95 if theta > 0 else -0.95
        start_pulse(n, 0.11, wz, 'lat_fix', 'turn')
        return out(0.11, wz, 0.0)

    # ---------- straight run in: keeps bl constant -----------------------
    if st == 'final_in':
        if not have:
            mem['rev0'] = mem['yaw_acc']
            go('search')
            return out(mem['turn_vx'], mem['spin'] * mem['turn_wz'], 0.33)
        if bf > 0.40:
            mem['appr_t'] = t
            go('approach')
            return out(0.18, 0.0, head_for(d))
        stop_at = fwd_tgt() + mem['over']
        if bf <= stop_at:
            mem['bf_cmd'] = bf
            go('settle2')
            return out(0.0, 0.0, 0.0)
        return out(0.13, 0.0, 0.0)

    if st == 'settle2':
        if mem['stt'] == 1:
            pass
        if mem['stt'] >= 7:
            if have:
                ov = mem['bf_cmd'] - bf
                mem['over'] = _c(0.5 * mem['over'] + 0.5 * ov, 0.0, 0.14)
            mem['adj_n'] = 0
            go('adjust')
        return out(0.0, 0.0, 0.0)

    # ====================================================================
    # ADJUST: last check (blind, odometry only) then kick.
    # ====================================================================
    if st == 'adjust':
        if not have:
            mem['rev0'] = mem['yaw_acc']
            go('search')
            return out(mem['turn_vx'], mem['spin'] * mem['turn_wz'], 0.33)
        if mem['foot'] is None:
            mem['foot'] = 'left' if bl >= 0.0 else 'right'
        if bl >= 0.014:
            mem['foot'] = 'left'
        elif bl <= -0.014:
            mem['foot'] = 'right'
        sg = sgn_foot()
        lat = bl * sg

        ok_f = (F_LO <= bf <= F_HI)
        ok_l = (L_LO <= lat <= L_HI)
        hurry = (elapsed > 50.0)

        if (ok_f and ok_l) or mem['adj_n'] >= 5 or hurry:
            if bf < 0.02 or bf > 0.20:
                pass  # clearly wrong, fall through to a correction
            else:
                mem['pre'] = world_ball()
                mem['kick_t'] = t
                mem['maxspd'] = 0.0
                go('kick_wait')
                return out(0.0, 0.0, 0.0, mem['foot'])

        mem['adj_n'] += 1

        if not ok_f:
            need = fwd_tgt() - bf
            n = int(_c(round(abs(need) / max(mem['fwd_gain'], 0.012)), 1, 4))
            vx = 0.14 if need > 0 else -0.15
            start_pulse(n, vx, 0.0, 'adjust', 'fwd')
            return out(vx, 0.0, 0.0)

        # forward distance fine but sideways offset wrong: back off and redo
        if mem['redo'] < 2:
            mem['redo'] += 1
            mem['latfix_n'] = 0
            start_pulse(5, -0.16, 0.0, 'lat_fix', 'fwd')
            return out(-0.16, 0.0, 0.0)

        mem['pre'] = world_ball()
        mem['kick_t'] = t
        mem['maxspd'] = 0.0
        go('kick_wait')
        return out(0.0, 0.0, 0.0, mem['foot'])

    # ---------- generic open-loop pulse with gain learning ---------------
    if st == 'pulse':
        p = mem['pulse']
        if p is None:
            go('adjust')
            return out(0.0, 0.0, 0.0)
        k = mem['stt']
        if k <= p['n']:
            return out(p['vx'], p['wz'], 0.0)
        if k < p['n'] + 6:
            return out(0.0, 0.0, 0.0)
        if p['kind'] == 'turn':
            g = abs(mem['yaw_acc'] - p['y0']) / max(p['n'], 1)
            if g > 0.006:
                mem['turn_gain'] = _c(0.5 * mem['turn_gain'] + 0.5 * g, 0.02, 0.40)
            else:
                mem['turn_gain'] = max(0.02, mem['turn_gain'] * 0.55)
        elif p['kind'] == 'fwd' and have:
            g = abs(p['bf0'] - bf) / max(p['n'], 1)
            if g > 0.003:
                mem['fwd_gain'] = _c(0.5 * mem['fwd_gain'] + 0.5 * g, 0.012, 0.05)
            else:
                mem['fwd_gain'] = max(0.012, mem['fwd_gain'] * 0.55)
        go(p['next'])
        return out(0.0, 0.0, 0.0)

    # ---------- waiting out the 3 s kick ---------------------------------
    if st == 'kick_wait':
        if t - mem['kick_t'] >= 3.2:
            go('post')
        return out(0.0, 0.0, 0.0)

    # ---------- back off, look, judge, retry ------------------------------
    if st == 'post':
        if moved_enough():
            go('done')
            return out(0.0, 0.0, 0.2)
        if mem['stt'] <= 8:
            return out(-0.17, 0.0, 0.33)
        if mem['stt'] <= 11:
            return out(0.0, 0.0, 0.33)
        if mem['stt'] >= 22 or (have and (vis or age < 1.5)):
            mem['attempts'] += 1
            mem['lat_i'] += 1
            mem['fwd_i'] += 1
            mem['foot'] = None
            mem['pre'] = None
            reset_fine()
            if have and (vis or age < 2.0):
                mem['appr_t'] = t
                go('approach')
                return out(0.14, 0.0, head_for(d))
            mem['rev0'] = mem['yaw_acc']
            mem['hidx'] = 0
            go('search')
            return out(mem['turn_vx'], mem['spin'] * mem['turn_wz'], 0.33)
        return out(0.0, 0.0, 0.33)

    mem['rev0'] = mem['yaw_acc']
    go('search')
    return out(mem['turn_vx'], mem['spin'] * mem['turn_wz'], 0.33)
