import math

def act(obs, mem):
    if 'phase' not in mem:
        mem['phase'] = 'search'
        mem['foot'] = 'right'
        mem['stop_t'] = 0

    t = obs['time_s']
    vis = obs['ball_visible']
    fwd = obs['ball_forward_m']
    lft = obs['ball_left_m']
    age = obs['ball_age_s']
    kicking = obs['kicking']

    if kicking:
        return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': None}

    phase = mem['phase']
    vx, wz, hd, kick = 0.0, 0.0, 0.35, None
    fresh = fwd is not None and (age is None or age < 1.5)

    def in_zone(foot, f, l):
        if f is None:
            return False
        f_ok = 0.055 <= f <= 0.105
        if foot == 'left':
            return f_ok and 0.015 <= l <= 0.070
        return f_ok and -0.070 <= l <= -0.015

    if phase == 'search':
        hd = 0.4
        vx, wz = 0.3, 1.5
        if vis:
            mem['phase'] = 'approach'

    elif phase == 'approach':
        if not fresh:
            mem['phase'] = 'search'
        else:
            dist = math.sqrt(fwd * fwd + lft * lft)
            ang = math.atan2(lft, fwd)

            if dist < 0.20:
                mem['foot'] = 'left' if lft >= 0 else 'right'
            foot = mem['foot']

            if vis and in_zone(foot, fwd, lft):
                mem['phase'] = 'stop'
                mem['stop_t'] = t
            elif dist < 0.13:
                hd = 0.5
                tgt_f = 0.08
                tgt_l = 0.045 if foot == 'left' else -0.045
                ef = fwd - tgt_f
                el = lft - tgt_l
                if abs(el) > 0.006:
                    wz = max(-1.5, min(1.5, el * 25))
                if abs(ef) > 0.01:
                    vx = max(-0.3, min(0.3, ef * 3))
            else:
                hd = 0.35
                if abs(ang) > 0.25:
                    wz = 1.5 if ang > 0 else -1.5
                    vx = 0.2
                else:
                    vx = 0.3
                    wz = max(-1.5, min(1.5, ang * 2.5))

    elif phase == 'stop':
        hd = 0
        if t - mem['stop_t'] > 0.5:
            foot = mem['foot']
            if vis and in_zone(foot, fwd, lft):
                mem['phase'] = 'kick'
            elif fresh:
                mem['phase'] = 'approach'
            else:
                mem['phase'] = 'search'

    elif phase == 'kick':
        hd = 0
        kick = mem['foot']
        mem['phase'] = 'done'

    elif phase == 'done':
        hd = 0.35
        mem['phase'] = 'search'

    return {'vx': vx, 'wz': wz, 'head_down': hd, 'kick': kick}
