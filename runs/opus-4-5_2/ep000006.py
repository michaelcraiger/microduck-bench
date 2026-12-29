import math

def act(obs, mem):
    if 'state' not in mem:
        mem['state'] = 'SEARCH'
        mem['stop_time'] = None
        mem['kick_foot'] = 'left'
    
    if obs['kicking']:
        return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': None}
    
    bf = obs['ball_forward_m']
    bl = obs['ball_left_m']
    age = obs['ball_age_s']
    t = obs['time_s']
    
    def ball_ok(max_age=2.0):
        return bf is not None and (age is None or age < max_age)
    
    if mem['state'] == 'SEARCH':
        if bf is not None:
            mem['state'] = 'APPROACH'
            mem['kick_foot'] = 'left' if bl >= 0 else 'right'
        return {'vx': 0.2, 'wz': 1.5, 'head_down': 0.5, 'kick': None}
    
    elif mem['state'] == 'APPROACH':
        if not ball_ok(2.0):
            mem['state'] = 'SEARCH'
            return {'vx': 0, 'wz': 1.5, 'head_down': 0.5, 'kick': None}
        
        # Update kick foot choice based on ball position
        if abs(bl) > 0.04:
            mem['kick_foot'] = 'left' if bl > 0 else 'right'
        
        kf = mem['kick_foot']
        
        # Check if in kick range
        fwd_ok = 0.055 <= bf <= 0.105
        side_ok = (0.015 <= bl <= 0.07) if kf == 'left' else (-0.07 <= bl <= -0.015)
        
        if fwd_ok and side_ok:
            mem['state'] = 'STOP'
            mem['stop_time'] = t
            return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': None}
        
        angle = math.atan2(bl, bf)
        
        if bf > 0.13:
            # Farther out - walk toward ball with minimal turning
            wz = max(-0.8, min(0.8, angle * 1.2))
            vx = 0.3
        else:
            # Close - fine positioning
            target_left = 0.04 if kf == 'left' else -0.04
            left_err = bl - target_left
            
            if abs(left_err) > 0.025:
                # Adjust lateral position - turn while moving forward slowly
                wz = max(-0.5, min(0.5, left_err * 5))
                vx = 0.08
            elif bf > 0.105:
                # Move forward to close gap
                vx = 0.15
                wz = left_err * 3
            elif bf < 0.055:
                # Too close - back up
                vx = -0.12
                wz = 0
            else:
                # We're in range
                mem['state'] = 'STOP'
                mem['stop_time'] = t
                return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': None}
        
        return {'vx': vx, 'wz': wz, 'head_down': 0.35, 'kick': None}
    
    elif mem['state'] == 'STOP':
        elapsed = t - mem['stop_time']
        if elapsed > 0.5:
            mem['state'] = 'DONE'
            return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': mem['kick_foot']}
        return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': None}
    
    else:
        return {'vx': 0, 'wz': 0, 'head_down': 0.3, 'kick': None}
