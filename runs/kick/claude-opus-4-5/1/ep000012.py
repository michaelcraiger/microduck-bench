import math

def act(obs, mem):
    if 'p' not in mem:
        mem['p'] = 'search'
        mem['foot'] = 'right'
        mem['stop_t'] = 0
        mem['pt'] = 0

    t = obs['time_s']
    vis = obs['ball_visible']
    fwd = obs['ball_forward_m']
    lft = obs['ball_left_m']
    age = obs['ball_age_s']
    p = mem['p']

    if obs['kicking']:
        return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': None}

    ok = fwd is not None and (age is None or age < 1.5)
    vx, wz, hd, kick = 0, 0, 0.45, None

    def go(np):
        mem['p'] = np
        mem['pt'] = t

    if p in ['approach', 'align'] and t - mem['pt'] > 18:
        go('search')
        p = 'search'

    if p == 'search':
        hd = 0.5
        vx, wz = 0.12, 1.1
        if vis and ok:
            go('approach')

    elif p == 'approach':
        if not ok:
            if age and age > 2:
                go('search')
            hd = 0.5
            wz = 0.5
        else:
            d = math.sqrt(fwd * fwd + lft * lft)
            a = math.atan2(lft, fwd)
            mem['foot'] = 'left' if lft > 0.01 else 'right'
            foot = mem['foot']
            tgt = 0.04 if foot == 'left' else -0.04

            fok = 0.055 <= fwd <= 0.105
            lok = (0.015 <= lft <= 0.07) if foot == 'left' else (-0.07 <= lft <= -0.015)

            if fok and lok:
                go('stop')
                mem['stop_t'] = t
            elif d < 0.16:
                go('align')
            else:
                hd = 0.4
                if abs(a) > 0.2:
                    wz = 1.2 if a > 0 else -1.2
                    vx = 0.12
                else:
                    vx = 0.28
                    wz = max(-0.4, min(0.4, a * 1.5))

    elif p == 'align':
        hd = 0.55
        if not ok:
            if age and age > 1.5:
                go('search')
        else:
            foot = mem['foot']
            tgt = 0.04 if foot == 'left' else -0.04
            el = lft - tgt
            ef = fwd - 0.08

            fok = 0.055 <= fwd <= 0.105
            lok = abs(el) < 0.03

            if fok and lok:
                go('stop')
                mem['stop_t'] = t
            elif abs(el) > 0.02:
                wz = 0.9 if el > 0 else -0.9
            elif ef > 0.02:
                vx = 0.25
            elif ef < -0.02:
                vx = -0.25
            else:
                go('stop')
                mem['stop_t'] = t

    elif p == 'stop':
        hd = 0
        if t - mem['stop_t'] > 0.5:
            if ok and 0.04 <= fwd <= 0.13:
                go('kick')
            elif ok:
                go('align')
            else:
                go('search')

    elif p == 'kick':
        hd = 0
        kick = mem['foot']
        go('done')

    elif p == 'done':
        go('search')

    return {'vx': vx, 'wz': wz, 'head_down': hd, 'kick': kick}
