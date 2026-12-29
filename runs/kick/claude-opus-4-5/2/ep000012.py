import math

def act(obs, mem):
    if 'state' not in mem:
        mem['state'] = 'SEARCH'
        mem['t0'] = obs['time_s']
        mem['kf'] = 'left'
    
    if obs['kicking']:
        return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': None}
    
    bf = obs['ball_forward_m']
    bl = obs['ball_left_m']
    age = obs['ball_age_s']
    t = obs['time_s']
    
    st = mem['state']
    stale = bf is None or (age is not None and age > 2.5)
    
    if st == 'SEARCH':
        if bf is not None:
            mem['state'] = 'WALK'
            mem['t0'] = t
            mem['kf'] = 'left' if bl >= 0 else 'right'
        return {'vx': 0.12, 'wz': 1.2, 'head_down': 0.55, 'kick': None}
    
    if stale:
        mem['state'] = 'SEARCH'
        return {'vx': 0, 'wz': 1.2, 'head_down': 0.55, 'kick': None}
    
    if abs(bl) > 0.05:
        mem['kf'] = 'left' if bl > 0 else 'right'
    kf = mem['kf']
    tgt = 0.042 if kf == 'left' else -0.042
    err = bl - tgt
    
    if st == 'WALK':
        fwd_ok = 0.055 <= bf <= 0.105
        side_ok = (0.02 <= bl <= 0.065) if kf == 'left' else (-0.065 <= bl <= -0.02)
        
        if fwd_ok and side_ok:
            mem['state'] = 'STOP'
            mem['t0'] = t
            return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': None}
        
        if t - mem['t0'] > 30 and bf < 0.15:
            mem['state'] = 'STOP'
            mem['t0'] = t
            return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': None}
        
        ang = math.atan2(bl, bf)
        
        if bf > 0.30:
            vx = 0.22
            wz = max(-1.0, min(1.0, ang * 2.5))
        elif bf > 0.12:
            vx = 0.12
            wz = max(-0.6, min(0.6, err * 7))
        elif bf < 0.05:
            vx = -0.12
            wz = 0
        else:
            vx = 0.06
            wz = max(-0.5, min(0.5, err * 10))
        
        return {'vx': vx, 'wz': wz, 'head_down': 0.5, 'kick': None}
    
    if st == 'STOP':
        if t - mem['t0'] < 0.5:
            return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': None}
        
        fwd_ok = 0.04 <= bf <= 0.12
        side_ok = (0.01 <= bl <= 0.08) if kf == 'left' else (-0.08 <= bl <= -0.01)
        
        if (fwd_ok and side_ok) or t - mem['t0'] > 1.0:
            mem['state'] = 'POST'
            return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': kf}
        else:
            mem['state'] = 'WALK'
            return {'vx': 0, 'wz': 0, 'head_down': 0.5, 'kick': None}
    
    if st == 'POST':
        mem['state'] = 'SEARCH'
        return {'vx': 0, 'wz': 0, 'head_down': 0.4, 'kick': None}
    
    return {'vx': 0, 'wz': 1.2, 'head_down': 0.55, 'kick': None}
