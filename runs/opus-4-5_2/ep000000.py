import math

def act(obs, mem):
    if 'state' not in mem:
        mem['state'] = 'SEARCH'
        mem['stop_start'] = None
        mem['kick_foot'] = None
        
    state = mem['state']
    vx = 0.0
    wz = 0.0
    head_down = 0.4
    kick = None
    
    if obs['kicking']:
        return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': None}
    
    ball_fwd = obs['ball_forward_m']
    ball_left = obs['ball_left_m']
    ball_age = obs['ball_age_s']
    
    def ball_ok():
        return ball_fwd is not None and (ball_age is None or ball_age < 2.5)
    
    if state == 'SEARCH':
        head_down = 0.5
        wz = 0.7
        if ball_fwd is not None:
            mem['state'] = 'APPROACH'
            
    elif state == 'APPROACH':
        head_down = 0.4
        
        if not ball_ok():
            mem['state'] = 'SEARCH'
            return {'vx': 0, 'wz': 0.7, 'head_down': 0.5, 'kick': None}
        
        dist = math.sqrt(ball_fwd**2 + ball_left**2)
        angle = math.atan2(ball_left, ball_fwd)
        
        kick_foot = 'left' if ball_left >= 0 else 'right'
        mem['kick_foot'] = kick_foot
        
        if kick_foot == 'left':
            target_left = 0.04
            side_ok = 0.02 <= ball_left <= 0.065
        else:
            target_left = -0.04
            side_ok = -0.065 <= ball_left <= -0.02
        target_fwd = 0.08
        fwd_ok = 0.06 <= ball_fwd <= 0.10
        
        if fwd_ok and side_ok:
            mem['state'] = 'STOP'
            mem['stop_start'] = obs['time_s']
        elif ball_fwd < 0 or abs(angle) > 1.0:
            wz = 0.8 if angle > 0 else -0.8
            vx = 0
        elif dist > 0.25:
            wz = angle * 1.5
            wz = max(-1.0, min(1.0, wz))
            vx = 0.18
        elif dist > 0.13:
            wz = angle * 2
            wz = max(-0.5, min(0.5, wz))
            vx = 0.08
        else:
            fwd_err = ball_fwd - target_fwd
            left_err = ball_left - target_left
            
            wz = left_err * 10
            wz = max(-0.4, min(0.4, wz))
            
            if ball_fwd < 0.04:
                vx = -0.1
            else:
                vx = fwd_err * 2
                vx = max(-0.06, min(0.06, vx))
                        
    elif state == 'STOP':
        head_down = 0
        vx = 0
        wz = 0
        
        if obs['time_s'] - mem['stop_start'] > 0.6:
            kick_foot = mem['kick_foot']
            
            if ball_fwd is not None:
                if kick_foot == 'left':
                    in_range = (0.05 <= ball_fwd <= 0.11) and (0.015 <= ball_left <= 0.07)
                else:
                    in_range = (0.05 <= ball_fwd <= 0.11) and (-0.07 <= ball_left <= -0.015)
                
                if in_range:
                    kick = kick_foot
                    mem['state'] = 'DONE'
                else:
                    mem['state'] = 'APPROACH'
            else:
                mem['state'] = 'SEARCH'
                
    return {'vx': vx, 'wz': wz, 'head_down': head_down, 'kick': kick}
