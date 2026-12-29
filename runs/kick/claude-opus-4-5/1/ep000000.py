import math

def act(obs, mem):
    if 'state' not in mem:
        mem['state'] = 'SEARCH'
        mem['stop_start'] = 0.0
        mem['kick_foot'] = 'right'
        mem['align_start'] = 0.0
    
    ball_visible = obs['ball_visible']
    ball_fwd = obs['ball_forward_m']
    ball_left = obs['ball_left_m']
    ball_age = obs['ball_age_s']
    kicking = obs['kicking']
    t = obs['time_s']
    
    vx, wz = 0.0, 0.0
    head_down = 0.45
    kick = None
    
    if kicking:
        return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': None}
    
    ball_ok = ball_fwd is not None and (ball_age is None or ball_age < 1.5)
    state = mem['state']
    
    if state == 'SEARCH':
        head_down = 0.5
        if ball_visible and ball_ok:
            mem['state'] = 'APPROACH'
        else:
            wz = 1.0
    
    elif state == 'APPROACH':
        head_down = 0.5
        
        if not ball_ok:
            mem['state'] = 'SEARCH'
        else:
            dist = math.sqrt(ball_fwd**2 + ball_left**2)
            ang = math.atan2(ball_left, ball_fwd)
            
            if dist < 0.18:
                mem['state'] = 'ALIGN'
                mem['align_start'] = t
                mem['kick_foot'] = 'left' if ball_left >= 0 else 'right'
            else:
                turn = max(-1.3, min(1.3, ang * 3))
                if abs(ang) > 0.2:
                    wz = turn
                    vx = 0.06
                else:
                    vx = min(0.2, max(0.08, dist * 0.5))
                    wz = ang * 1.5
    
    elif state == 'ALIGN':
        head_down = 0.55
        
        if not ball_ok:
            mem['state'] = 'SEARCH'
        elif t - mem['align_start'] > 12:
            mem['state'] = 'APPROACH'
        else:
            foot = mem['kick_foot']
            tgt_f = 0.08
            tgt_s = 0.04 if foot == 'left' else -0.04
            
            err_f = ball_fwd - tgt_f
            err_s = ball_left - tgt_s
            
            f_ok = 0.055 <= ball_fwd <= 0.105
            s_ok = (0.015 <= ball_left <= 0.07) if foot == 'left' else (-0.07 <= ball_left <= -0.015)
            
            if f_ok and s_ok:
                mem['state'] = 'STOP'
                mem['stop_start'] = t
            else:
                if abs(err_s) > 0.01:
                    sign_s = 1 if err_s > 0 else -1
                    wz = sign_s * max(0.25, min(0.5, abs(err_s * 10)))
                
                if abs(err_f) > 0.015:
                    sign_f = 1 if err_f > 0 else -1
                    vx = sign_f * max(0.06, min(0.1, abs(err_f * 2)))
    
    elif state == 'STOP':
        head_down = 0.0
        if t - mem['stop_start'] > 0.6:
            mem['state'] = 'KICK'
    
    elif state == 'KICK':
        head_down = 0.0
        kick = mem['kick_foot']
        mem['state'] = 'DONE'
    
    return {'vx': vx, 'wz': wz, 'head_down': head_down, 'kick': kick}
