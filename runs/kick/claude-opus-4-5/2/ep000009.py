import math

def act(obs, mem):
    if 'state' not in mem:
        mem['state'] = 'SEARCH'
        mem['t0'] = None
        mem['kf'] = 'left'
    
    if obs['kicking']:
        return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': None}
    
    bf = obs['ball_forward_m']
    bl = obs['ball_left_m']
    age = obs['ball_age_s']
    t = obs['time_s']
    vis = obs['ball_visible']
    
    fresh = bf is not None and (age is None or age < 0.6)
    lost = bf is None or (age is not None and age > 2.5)
    
    st = mem['state']
    
    if st == 'SEARCH':
        if vis:
            mem['state'] = 'APPROACH'
            mem['kf'] = 'left' if bl >= 0 else 'right'
        return {'vx': 0.12, 'wz': 1.2, 'head_down': 0.55, 'kick': None}
    
    if st == 'APPROACH':
        if lost:
            mem['state'] = 'SEARCH'
            return {'vx': 0, 'wz': 1.2, 'head_down': 0.55, 'kick': None}
        
        if abs(bl) > 0.03:
            mem['kf'] = 'left' if bl > 0 else 'right'
        
        ang = math.atan2(bl, bf) if bf > 0 else 0
        
        # Stop early to avoid pushing ball
        if bf < 0.22 and fresh:
            mem['state'] = 'CAREFUL'
            mem['t0'] = t
            return {'vx': 0, 'wz': 0, 'head_down': 0.5, 'kick': None}
        
        wz = max(-1.2, min(1.2, ang * 2.0))
        vx = 0.22 if bf > 0.4 else 0.14
        return {'vx': vx, 'wz': wz, 'head_down': 0.45, 'kick': None}
    
    if st == 'CAREFUL':
        if lost:
            mem['state'] = 'SEARCH'
            return {'vx': 0, 'wz': 1.2, 'head_down': 0.55, 'kick': None}
        
        kf = mem['kf']
        tgt = 0.042 if kf == 'left' else -0.042
        err = bl - tgt
        
        # Align laterally first
        if abs(err) > 0.012 and fresh:
            wz = max(-0.5, min(0.5, err * 14))
            return {'vx': 0, 'wz': wz, 'head_down': 0.5, 'kick': None}
        
        if fresh:
            fwd_ok = 0.055 <= bf <= 0.105
            side_ok = (0.015 <= bl <= 0.07) if kf == 'left' else (-0.07 <= bl <= -0.015)
            
            if fwd_ok and side_ok:
                mem['state'] = 'STOP'
                mem['t0'] = t
                return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': None}
            
            if bf > 0.105:
                mem['state'] = 'STEP'
                mem['t0'] = t
            elif bf < 0.055:
                mem['state'] = 'BACK'
                mem['t0'] = t
        
        return {'vx': 0, 'wz': 0, 'head_down': 0.5, 'kick': None}
    
    if st == 'STEP':
        if t - mem['t0'] < 0.25:
            return {'vx': 0.1, 'wz': 0, 'head_down': 0.5, 'kick': None}
        mem['state'] = 'PAUSE'
        mem['t0'] = t
        return {'vx': 0, 'wz': 0, 'head_down': 0.5, 'kick': None}
    
    if st == 'BACK':
        if t - mem['t0'] < 0.2:
            return {'vx': -0.1, 'wz': 0, 'head_down': 0.5, 'kick': None}
        mem['state'] = 'PAUSE'
        mem['t0'] = t
        return {'vx': 0, 'wz': 0, 'head_down': 0.5, 'kick': None}
    
    if st == 'PAUSE':
        if t - mem['t0'] < 0.4:
            return {'vx': 0, 'wz': 0, 'head_down': 0.5, 'kick': None}
        mem['state'] = 'CAREFUL'
        mem['t0'] = t
        return {'vx': 0, 'wz': 0, 'head_down': 0.5, 'kick': None}
    
    if st == 'STOP':
        if t - mem['t0'] < 0.6:
            return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': None}
        mem['state'] = 'POST'
        return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': mem['kf']}
    
    if st == 'POST':
        mem['state'] = 'SEARCH'
        return {'vx': 0, 'wz': 0, 'head_down': 0.4, 'kick': None}
    
    return {'vx': 0, 'wz': 1.2, 'head_down': 0.55, 'kick': None}
