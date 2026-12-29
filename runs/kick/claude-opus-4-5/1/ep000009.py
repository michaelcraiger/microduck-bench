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

    if obs['kicking']:
        return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': None}

    phase = mem['phase']
    fresh = fwd is not None and (age is None or age < 1.5)

    def kickable(foot, f, l):
        if f is None:
            return False
        if not (0.05 <= f <= 0.18):
            return False
        if foot == 'left':
            return 0.015 <= l <= 0.08
        return -0.08 <= l <= -0.015

    vx, wz, hd, kick = 0.0, 0.0, 0.4, None

    if phase == 'search':
        hd = 0.45
        vx, wz = 0.25, 1.2
        if vis and fresh:
            mem['phase'] = 'approach'

    elif phase == 'approach':
        if not fresh:
            if age and age > 2.0:
                mem['phase'] = 'search'
            hd = 0.5
            wz = 0.7
        else:
            dist = math.sqrt(fwd * fwd + lft * lft)
            ang = math.atan2(lft, fwd)

            if dist < 0.30:
                mem['foot'] = 'left' if lft > 0.01 else 'right'
            foot = mem['foot']

            if vis and kickable(foot, fwd, lft):
                mem['phase'] = 'stop'
                mem['stop_t'] = t
            elif dist < 0.25:
                hd = 0.55
                tgt_f = 0.11
                tgt_l = 0.05 if foot == 'left' else -0.05
                ef = fwd - tgt_f
                el = lft - tgt_l

                if abs(el) > 0.008:
                    wz = 1.0 if el > 0 else -1.0
                if abs(ef) > 0.015:
                    vx = 0.12 if ef > 0 else -0.12
            else:
                hd = 0.4
                if abs(ang) > 0.2:
                    wz = 1.1 if ang > 0 else -1.1
                    vx = 0.15
                else:
                    vx = 0.22
                    wz = max(-1.0, min(1.0, ang * 2.5))

    elif phase == 'stop':
        hd = 0
        if t - mem['stop_t'] > 0.5:
            if vis and kickable(mem['foot'], fwd, lft):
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
        mem['phase'] = 'search'

    return {'vx': vx, 'wz': wz, 'head_down': hd, 'kick': kick}
