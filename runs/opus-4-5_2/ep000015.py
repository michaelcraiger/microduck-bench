import math

def act(obs, mem):
    if 'state' not in mem:
        mem['state'] = 'SEARCH'
        mem['t0'] = obs['time_s']
        mem['approach_t'] = None
        mem['kf'] = 'left'
        mem['steps'] = 0
    
    if obs['kicking']:
        return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': None}
    
    bf = obs['ball_forward_m']
    bl = obs['ball_left_m']
    age = obs['ball_age_s']
    t = obs['time_s']
    st = mem['state']
    stale = bf is None or (age is not None and age > 3.0)
    
    if mem['approach_t'] and t - mem['approach_t'] > 40 and st not in ['STOP', 'KICKED']:
        mem['state'] = 'STOP'
        mem['t0'] = t
    
    if st == 'SEARCH':
        if bf is not None:
            mem['state'] = 'WALK'
            mem['approach_t'] = t
            mem['t0'] = t
            mem['kf'] = 'left' if bl >= 0 else 'right'
        return {'vx': 0.1, 'wz': 1.2, 'head_down': 0.55, 'kick': None}
    
    if stale and st not in ['STOP', 'KICKED']:
        mem['state'] = 'SEARCH'
        mem['approach_t'] = None
        return {'vx': 0, 'wz': 1.2, 'head_down': 0.55, 'kick': None}
    
    if bf is not None and bl is not None and abs(bl) > 0.07:
        mem['kf'] = 'left' if bl > 0 else 'right'
    kf = mem['kf']
    
    side_ok = bl is not None and ((0.0 <= bl <= 0.09) if kf == 'left' else (-0.09 <= bl <= 0.0))
    fwd_ok = bf is not None and 0.04 <= bf <= 0.12
    
    if st == 'WALK':
        if bf is not None and bf < 0.32:
            mem['state'] = 'SETTLE'
            mem['t0'] = t
            return {'vx': 0, 'wz': 0, 'head_down': 0.4, 'kick': None}
        ang = math.atan2(bl, bf) if bf and bf > 0 else 0
        return {'vx': 0.25, 'wz': max(-1.0, min(1.0, ang * 2.0)), 'head_down': 0.5, 'kick': None}
    
    if st == 'SETTLE':
        if t - mem['t0'] < 0.5:
            return {'vx': 0, 'wz': 0, 'head_down': 0.4, 'kick': None}
        mem['state'] = 'POSITION'
        return {'vx': 0, 'wz': 0, 'head_down': 0.4, 'kick': None}
    
    if st == 'POSITION':
        if fwd_ok and side_ok:
            mem['state'] = 'STOP'
            mem['t0'] = t
            return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': None}
        
        if mem['steps'] > 20:
            mem['state'] = 'STOP'
            mem['t0'] = t
            return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': None}
        
        if not side_ok and bl is not None:
            tgt = 0.045 if kf == 'left' else -0.045
            err = bl - tgt
            if abs(err) > 0.025:
                mem['state'] = 'TURN'
                mem['t0'] = t
                mem['turn_dir'] = 1 if err > 0 else -1
                return {'vx': 0, 'wz': 0, 'head_down': 0.4, 'kick': None}
        
        if bf is not None:
            if bf > 0.12:
                mem['state'] = 'STEP_FWD'
                mem['t0'] = t
                mem['steps'] += 1
            elif bf < 0.04:
                mem['state'] = 'STEP_BACK'
                mem['t0'] = t
                mem['steps'] += 1
            else:
                mem['state'] = 'STOP'
                mem['t0'] = t
        else:
            mem['state'] = 'STOP'
            mem['t0'] = t
        return {'vx': 0, 'wz': 0, 'head_down': 0.4, 'kick': None}
    
    if st == 'TURN':
        if t - mem['t0'] < 0.3:
            return {'vx': 0, 'wz': 0.9 * mem.get('turn_dir', 1), 'head_down': 0.4, 'kick': None}
        mem['state'] = 'SETTLE'
        mem['t0'] = t
        return {'vx': 0, 'wz': 0, 'head_down': 0.4, 'kick': None}
    
    if st == 'STEP_FWD':
        if t - mem['t0'] < 0.3:
            return {'vx': 0.25, 'wz': 0, 'head_down': 0.4, 'kick': None}
        mem['state'] = 'SETTLE'
        mem['t0'] = t
        return {'vx': 0, 'wz': 0, 'head_down': 0.4, 'kick': None}
    
    if st == 'STEP_BACK':
        if t - mem['t0'] < 0.25:
            return {'vx': -0.2, 'wz': 0, 'head_down': 0.4, 'kick': None}
        mem['state'] = 'SETTLE'
        mem['t0'] = t
        return {'vx': 0, 'wz': 0, 'head_down': 0.4, 'kick': None}
    
    if st == 'STOP':
        if t - mem['t0'] < 0.5:
            return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': None}
        mem['state'] = 'KICKED'
        return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': kf}
    
    return {'vx': 0, 'wz': 0, 'head_down': 0.3, 'kick': None}
