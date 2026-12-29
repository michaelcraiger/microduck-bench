import math

def act(obs, mem):
    if 'phase' not in mem:
        mem['phase'] = 'search'
        mem['foot'] = 'right'
        mem['stop_t'] = 0
        mem['phase_t'] = 0

    t = obs['time_s']
    vis = obs['ball_visible']
    fwd = obs['ball_forward_m']
    lft = obs['ball_left_m']
    age = obs['ball_age_s']

    if obs['kicking']:
        return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': None}

    phase = mem['phase']
    has_pos = fwd is not None and (age is None or age < 3.0)
    
    vx, wz, hd, kick = 0.0, 0.0, 0.4, None

    def go(p):
        mem['phase'] = p
        mem['phase_t'] = t

    if phase == 'approach' and t - mem['phase_t'] > 15:
        go('search')
        phase = 'search'

    if phase == 'search':
        hd = 0.4
        wz = 1.5
        if vis and has_pos:
            go('approach')

    elif phase == 'approach':
        if not has_pos:
            go('search')
        else:
            ang = math.atan2(lft, fwd)
            mem['foot'] = 'left' if lft > 0 else 'right'
            
            if fwd < 0.12:
                go('stop')
                mem['stop_t'] = t
            elif abs(ang) > 0.15:
                hd = 0.4
                wz = 1.5 if ang > 0 else -1.5
            else:
                hd = 0.5
                vx = 0.3

    elif phase == 'stop':
        hd = 0.0
        if t - mem['stop_t'] > 0.5:
            if has_pos and fwd < 0.16:
                go('kick')
            elif has_pos:
                go('approach')
            else:
                go('search')

    elif phase == 'kick':
        hd = 0.0
        kick = mem['foot']
        go('done')

    elif phase == 'done':
        go('search')

    return {'vx': vx, 'wz': wz, 'head_down': hd, 'kick': kick}
