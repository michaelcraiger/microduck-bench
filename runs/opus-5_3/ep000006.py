import math


def _c(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


# ---- geometry of a connecting kick (ball pos in trunk frame) --------------
F_TGT = 0.085
F_LO, F_HI = 0.042, 0.125
L_TGT0 = 0.048
L_LO, L_HI = 0.016, 0.095


def act(obs, mem):
    t = obs.get('time_s')
    if t is None:
        t = 0.0

    if 'st' not in mem:
        mem['st'] = 'search'
        mem['stt'] = 0
        mem['tick'] = 0
        mem['t0'] = t
        mem['mt'] = 0.0            # accumulated *motion* time
        mem['head'] = 0.30
        mem['spin'] = 1.0
        mem['yprev'] = None
        mem['yawa'] = 0.0
        mem['rev0'] = 0.0
        mem['foot'] = None
        mem['stop_bf'] = 0.155     # bf at which we command "stop"
        mem['fgain'] = 0.032       # metres gained per pulse tick
        mem['latb'] = 0.0          # learned lateral-target bias
        mem['pre'] = None
        mem['kick_t'] = -99.0
        mem['tries'] = 0
        mem['adj'] = 0
        mem['redo'] = 0
        mem['scans'] = 0
        mem['distrust'] = False
        mem['pulse'] = None
        mem['bf_cmd'] = 0.18
        mem['appr_t'] = t
        mem['still'] = 0

    mem['tick'] += 1
    mem['stt'] += 1

    # ---------------- odometry yaw unwrap ---------------------------------
    yaw = obs.get('yaw_rad')
    if yaw is None:
        yaw = 0.0
    if mem['yprev'] is None:
        mem['yprev'] = yaw
    dy = yaw - mem['yprev']
    while dy > math.pi:
        dy -= 2.0 * math.pi
    while dy < -math.pi:
        dy += 2.0 * math.pi
    mem['yawa'] += dy
    mem['yprev'] = yaw

    # ---------------- ball ------------------------------------------------
    bf = obs.get('ball_forward_m')
    bl = obs.get('ball_left_m')
    vis = bool(obs.get('ball_visible'))
    age = obs.get('ball_age_s')
    spd = obs.get('ball_speed_mps')
    if age is None:
        age = 99.0
    have = (bf is not None and bl is not None)
    d = math.hypot(bf, bl) if have else None
    if vis:
        mem['distrust'] = False

    # ---------------- helpers ---------------------------------------------
    def out(vx, wz, head_t, kick=None):
        # the learned gait ignores small commands: never ask for a tiny move
        if abs(vx) < 0.06:
            vx = 0.0
        elif abs(vx) < 0.15:
            vx = 0.15 if vx > 0 else -0.15
        if abs(wz) < 0.12:
            wz = 0.0
        elif abs(wz) < 0.40:
            wz = 0.40 if wz > 0 else -0.40
        vx = _c(vx, -0.30, 0.30)
        wz = _c(wz, -1.50, 1.50)
        h = mem['head'] + _c(head_t - mem['head'], -0.30, 0.30)
        h = _c(h, 0.0, 0.6)
        mem['head'] = h
        if vx == 0.0 and wz == 0.0:
            mem['still'] += 1
        else:
            mem['still'] = 0
            mem['mt'] += 0.2
        return {'vx': vx, 'wz': wz, 'head_down': h, 'kick': kick}

    def go(s):
        mem['st'] = s
        mem['stt'] = 0

    def head_for(dd):
        if dd is None:
            return 0.30
        return _c(math.atan2(0.19, max(dd, 0.06)) - 0.03, 0.05, 0.60)

    def world_ball():
        x = obs.get('x_m') or 0.0
        y = obs.get('y_m') or 0.0
        return (x + bf * math.cos(yaw) - bl * math.sin(yaw),
                y + bf * math.sin(yaw) + bl * math.cos(yaw))

    def moved_enough():
        if mem['pre'] is None or not have or age > 2.0:
            return False
        wx, wy = world_ball()
        return math.hypot(wx - mem['pre'][0], wy - mem['pre'][1]) >= 0.30

    def lat_target():
        return _c(L_TGT0 + mem['latb'], 0.020, 0.095)

    def learn_lat():
        if not have:
            return
        sg = 1.0 if mem['foot'] != 'right' else -1.0
        if mem['foot'] is None:
            sg = 1.0 if bl >= 0.0 else -1.0
        err = lat_target() - sg * bl
        mem['latb'] = _c(mem['latb'] + 0.6 * err, -0.030, 0.050)

    def start_pulse(n, vx, wz, nxt, kind, hd=0.0):
        mem['pulse'] = {'n': int(_c(n, 1, 6)), 'vx': vx, 'wz': wz,
                        'next': nxt, 'kind': kind, 'head': hd,
                        'bf0': bf if have else 0.0}
        go('pulse')

    def to_search(hd=0.30):
        mem['rev0'] = mem['yawa']
        go('search')
        return out(0.17, mem['spin'] * 1.1, hd)

    st = mem['st']
    mt = mem['mt']

    # ---------------- kick in progress: commands ignored -------------------
    if obs.get('kicking'):
        if st != 'kick_wait':
            mem['kick_t'] = t
            go('kick_wait')
        return out(0.0, 0.0, 0.0)

    if st == 'done':
        return out(0.0, 0.0, 0.30)

    # ======================================================================
    # SEARCH - a pure spin does nothing (the gait needs forward speed), so
    # turn on a tight arc while sweeping the head through the band where a
    # ball 0.35-0.9 m away projects.
    # ======================================================================
    if st == 'search':
        if have and (vis or (not mem['distrust'] and age < 12.0)):
            mem['appr_t'] = t
            mem['foot'] = None
            go('approach')
            return out(0.18, 0.0, head_for(d))
        if abs(mem['yawa'] - mem['rev0']) > 7.0:
            mem['rev0'] = mem['yawa']
            mem['spin'] = -mem['spin']
            go('reloc')
            return out(0.26, 0.0, 0.35)
        k = mem['stt'] % 6
        ht = 0.10 + 0.48 * ((k / 3.0) if k <= 3 else ((6 - k) / 3.0))
        return out(0.17, mem['spin'] * 1.15, ht)

    if st == 'reloc':
        if have and (vis or (not mem['distrust'] and age < 6.0)):
            mem['appr_t'] = t
            mem['foot'] = None
            go('approach')
            return out(0.18, 0.0, head_for(d))
        if mem['stt'] >= 9:
            mem['rev0'] = mem['yawa']
            go('search')
            return out(0.17, mem['spin'] * 1.15, 0.35)
        return out(0.26, 0.0, 0.35)

    # ======================================================================
    # APPROACH - pure pursuit of an aim point offset sideways from the ball,
    # so that straight-line motion leaves the ball on the kicking foot.
    # ======================================================================
    if st == 'approach':
        if not have:
            return to_search()
        if mem['tries'] > 0 and moved_enough():
            go('done')
            return out(0.0, 0.0, 0.30)
        if bf < 0.33 and age > 3.0 and not vis:
            mem['scans'] = 0
            go('scan')
            return out(0.0, 0.0, 0.50)
        if (t - mem['appr_t']) > 25.0:
            mem['appr_t'] = t
            mem['distrust'] = True
            return to_search()

        if mem['foot'] is None and d < 0.55:
            mem['foot'] = 'left' if bl >= -0.010 else 'right'
        sg = 1.0 if mem['foot'] != 'right' else -1.0
        lat = sg * lat_target()

        # too close but badly off to the side: make room first
        if bf < 0.24 and abs(bl) > 0.15:
            start_pulse(6, -0.26, 0.0, 'approach', 'none', 0.45)
            return out(0.0, 0.0, 0.45)

        if -0.04 < bf <= mem['stop_bf'] and abs(bl) < 0.15:
            mem['bf_cmd'] = bf
            go('brake')
            return out(0.0, 0.0, 0.60)

        e = math.atan2(bl - lat, max(bf, 0.07))
        ht = head_for(d)
        if age > 1.2 and bf > 0.28:
            ht = _c(ht + 0.14 * math.sin(mem['tick'] * 0.9), 0.05, 0.60)

        if abs(e) > 0.50:
            return out(0.15, 1.25 if e > 0 else -1.25, ht)

        if bf > 0.50:
            vx = 0.28
        elif bf > 0.30:
            vx = 0.24
        else:
            vx = 0.20
        wz = 0.0 if abs(e) < 0.10 else _c(3.0 * e, -1.10, 1.10)
        return out(vx, wz, ht)

    # ---------------- stood where the ball should be, see nothing ---------
    if st == 'scan':
        if vis:
            mem['appr_t'] = t
            go('approach')
            return out(0.0, 0.0, head_for(d))
        k = mem['stt']
        if k <= 10:
            ht = 0.05 + 0.55 * ((k / 5.0) if k <= 5 else ((10 - k) / 5.0))
            return out(0.0, 0.0, ht)
        if k <= 17:
            return out(0.16, mem['spin'] * 1.15, 0.40)
        mem['scans'] += 1
        if mem['scans'] >= 2:
            mem['distrust'] = True
            return to_search()
        go('scan')
        return out(0.0, 0.0, 0.35)

    # ---------------- stop, settle, level the head ------------------------
    if st == 'brake':
        if mem['stt'] <= 3:
            return out(0.0, 0.0, 0.60)
        if mem['stt'] <= 7:
            return out(0.0, 0.0, 0.0)
        if have:
            ov = _c(mem['bf_cmd'] - bf, -0.03, 0.15)
            mem['stop_bf'] = _c(F_TGT + ov, 0.10, 0.26)
        mem['adj'] = 0
        go('check')
        return out(0.0, 0.0, 0.0)

    # ======================================================================
    # CHECK - last look, small open-loop corrections, then KICK.
    # Strongly biased towards actually kicking: a miss costs ~5 s, never
    # kicking costs the whole episode.
    # ======================================================================
    if st == 'check':
        if not have:
            return to_search()
        if spd is not None and spd > 0.09 and mem['stt'] < 15 and mt < 48.0:
            return out(0.0, 0.0, 0.0)      # ball still rolling: wait

        foot = 'left' if bl >= 0.0 else 'right'
        lat = abs(bl)
        okf = (F_LO <= bf <= F_HI)
        okl = (L_LO <= lat <= L_HI)
        lax = (mt > 38.0) or (mem['adj'] >= 4) or (mem['stt'] > 40)

        if (okf and okl) or (lax and 0.015 <= bf <= 0.17 and lat <= 0.15):
            learn_lat()
            mem['foot'] = foot
            mem['pre'] = world_ball()
            mem['kick_t'] = t
            mem['tries'] += 1
            go('kick_wait')
            return out(0.0, 0.0, 0.0, foot)

        if not okf and mem['adj'] < 4:
            mem['adj'] += 1
            need = F_TGT - bf
            n = int(_c(round(abs(need) / max(mem['fgain'], 0.008)), 1, 6))
            v = 0.20 if need > 0 else -0.22
            start_pulse(n, v, 0.0, 'check', 'fwd', 0.0)
            return out(0.0, 0.0, 0.0)

        if mem['redo'] < 2:
            mem['redo'] += 1
            mem['adj'] = 0
            learn_lat()
            mem['foot'] = None
            mem['appr_t'] = t
            start_pulse(6, -0.26, 0.0, 'approach', 'none', 0.45)
            return out(0.0, 0.0, 0.20)

        learn_lat()
        mem['foot'] = foot
        mem['pre'] = world_ball()
        mem['kick_t'] = t
        mem['tries'] += 1
        go('kick_wait')
        return out(0.0, 0.0, 0.0, foot)

    # ---------------- open-loop pulse, with gain learning -----------------
    if st == 'pulse':
        p = mem['pulse']
        if p is None:
            go('check')
            return out(0.0, 0.0, 0.0)
        k = mem['stt']
        if k <= p['n']:
            return out(p['vx'], p['wz'], p['head'])
        if k < p['n'] + 5:
            return out(0.0, 0.0, p['head'])
        if p['kind'] == 'fwd' and have:
            g = abs(p['bf0'] - bf) / max(p['n'], 1)
            if g > 0.004:
                mem['fgain'] = _c(0.5 * mem['fgain'] + 0.5 * g, 0.008, 0.060)
            else:
                mem['fgain'] = _c(mem['fgain'] * 0.55, 0.008, 0.060)
        go(p['next'])
        return out(0.0, 0.0, p['head'])

    # ---------------- 3 s of kick ----------------------------------------
    if st == 'kick_wait':
        if t - mem['kick_t'] < 3.2:
            return out(0.0, 0.0, 0.0)
        go('post')
        return out(0.0, 0.0, 0.45)

    # ---------------- back off, look, judge, retry ------------------------
    if st == 'post':
        if moved_enough():
            go('done')
            return out(0.0, 0.0, 0.30)
        if mem['stt'] <= 5:
            return out(-0.24, 0.0, 0.40)
        if mem['stt'] <= 9:
            return out(0.0, 0.0, 0.45)
        if mem['stt'] <= 22 and not (vis or age < 1.0):
            k = mem['stt'] % 6
            ht = 0.12 + 0.46 * ((k / 3.0) if k <= 3 else ((6 - k) / 3.0))
            return out(0.0, 0.0, ht)
        mem['foot'] = None
        mem['adj'] = 0
        mem['redo'] = 0
        mem['pre'] = None
        mem['appr_t'] = t
        if have and (vis or age < 4.0):
            go('approach')
            return out(0.18, 0.0, head_for(d))
        return to_search()

    return to_search()
