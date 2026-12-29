import math

def act(obs, mem):
    if 'phase' not in mem:
        mem['phase'] = 'search'
        mem['foot'] = 'right'
        mem['stop_t'] = 0
        mem['foot_locked'] = False
        mem['approach_t'] = 0

    vis = obs['ball_visible']
    fwd = obs['ball_forward_m']
    lft = obs['ball_left_m']
    age = obs['ball_age_s']
    t = obs['time_s']

    if obs['kicking']:
        return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': None}

    ok = fwd is not None and (age is None or age < 1.5)
    vx, wz, hd, kick = 0.0, 0.0, 0.4, None
    phase = mem['phase']

    if phase == 'search':
        hd = 0.35 if int(t * 2) % 2 == 0 else 0.55
        vx, wz = 0.3, 1.5
        if vis:
            mem['phase'] = 'approach'
            mem['foot_locked'] = False
            mem['approach_t'] = t

    elif phase == 'approach':
        if not ok:
            mem['phase'] = 'search'
            mem['foot_locked'] = False
        elif t - mem['approach_t'] > 30:
            mem['phase'] = 'search'
            mem['foot_locked'] = False
        else:
            d = math.sqrt(fwd * fwd + lft * lft)
            a = math.atan2(lft, fwd)
            hd = 0.35 if d > 0.25 else 0.5

            if d < 0.18 and not mem['foot_locked']:
                mem['foot'] = 'left' if lft > 0 else 'right'
                mem['foot_locked'] = True

            foot = mem['foot']
            f_ok = 0.055 < fwd < 0.11
            s_ok = (0.015 < lft < 0.07) if foot == 'left' else (-0.07 < lft < -0.015)

            if f_ok and s_ok:
                mem['phase'] = 'stop'
                mem['stop_t'] = t
            elif d < 0.14:
                hd = 0.55
                tgt_l = 0.04 if foot == 'left' else -0.04
                ef = fwd - 0.08
                el = lft - tgt_l
                if abs(el) > 0.008:
                    wz = 1.5 if el > 0 else -1.5
                if abs(ef) > 0.012:
                    vx = 0.3 if ef > 0 else -0.3
            else:
                if abs(a) > 0.2:
                    wz = 1.5 if a > 0 else -1.5
                    vx = 0.2
                else:
                    vx = 0.3
                    wz = min(1.5, max(-1.5, a * 3))

    elif phase == 'stop':
        hd = 0
        if t - mem['stop_t'] > 1.0:
            mem['phase'] = 'kick'

    elif phase == 'kick':
        hd = 0
        kick = mem['foot']
        mem['phase'] = 'done'

    return {'vx': vx, 'wz': wz, 'head_down': hd, 'kick': kick}
