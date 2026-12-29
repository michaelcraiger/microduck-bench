import math

def act(obs, mem):
    if 'state' not in mem:
        mem['state'] = 'SEARCH'
        mem['stop_start'] = None
        mem['search_dir'] = 1
        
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
    
    def ball_fresh():
        return ball_fwd is not None and (ball_age is None or ball_age < 2.0)
    
    if state == 'SEARCH':
        head_down = 0.45
        # Use max turn rate and walk forward to actually turn
        wz = 1.5 * mem['search_dir']
        vx = 0.15  # Walk forward while turning to sweep area
        
        if ball_fwd is not None:
            mem['state'] = 'APPROACH'
            
    elif state == 'APPROACH':
        head_down = 0.4
        
        if not ball_fresh():
            mem['state'] = 'SEARCH'
            mem['search_dir'] = 1 if (ball_left is None or ball_left >= 0) else -1
            return {'vx': 0, 'wz': 1.5 * mem['search_dir'], 'head_down': 0.45, 'kick': None}
        
        dist = math.sqrt(ball_fwd**2 + ball_left**2)
        angle = math.atan2(ball_left, ball_fwd)
        
        # Choose kick foot based on ball side
        kick_foot = 'left' if ball_left >= 0 else 'right'
        mem['kick_foot'] = kick_foot
        
        # Target position for kick
        if kick_foot == 'left':
            target_left = 0.04
        else:
            target_left = -0.04
        target_fwd = 0.08
        
        # Check if in kick range
        if kick_foot == 'left':
            side_ok = 0.015 <= ball_left <= 0.07
        else:
            side_ok = -0.07 <= ball_left <= -0.015
        fwd_ok = 0.055 <= ball_fwd <= 0.11
        
        if fwd_ok and side_ok:
            mem['state'] = 'STOP'
            mem['stop_start'] = obs['time_s']
        elif dist > 0.30:
            # Far away - walk toward ball aggressively
            wz = max(-1.5, min(1.5, angle * 3.0))
            vx = 0.25
        elif dist > 0.15:
            # Getting closer - moderate approach
            wz = max(-1.2, min(1.2, angle * 2.5))
            vx = 0.15
        else:
            # Close - fine positioning
            left_err = ball_left - target_left
            fwd_err = ball_fwd - target_fwd
            
            # Rotate to align
            wz = max(-1.0, min(1.0, left_err * 15))
            
            # Move forward/back
            if ball_fwd < 0.05:
                vx = -0.15
            elif ball_fwd > 0.12:
                vx = 0.12
            else:
                vx = max(-0.1, min(0.1, fwd_err * 1.5))
                        
    elif state == 'STOP':
        head_down = 0
        vx = 0
        wz = 0
        
        elapsed = obs['time_s'] - mem['stop_start']
        
        if elapsed > 0.5:
            kick_foot = mem['kick_foot']
            
            # Check kick range with current ball position
            if ball_fwd is not None and (ball_age is None or ball_age < 1.0):
                if kick_foot == 'left':
                    in_range = (0.05 <= ball_fwd <= 0.12) and (0.01 <= ball_left <= 0.08)
                else:
                    in_range = (0.05 <= ball_fwd <= 0.12) and (-0.08 <= ball_left <= -0.01)
                
                if in_range:
                    kick = kick_foot
                    mem['state'] = 'DONE'
                else:
                    mem['state'] = 'APPROACH'
            else:
                mem['state'] = 'SEARCH'
    
    elif state == 'DONE':
        vx = 0
        wz = 0
        head_down = 0.3
                
    return {'vx': vx, 'wz': wz, 'head_down': head_down, 'kick': kick}
