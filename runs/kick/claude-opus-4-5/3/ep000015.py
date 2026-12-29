import math

def act(obs, mem):
    if 'state' not in mem:
        mem['state'] = 'SEARCH'
        mem['kick_foot'] = 'left'
        mem['stop_start'] = None

    t = obs['time_s']
    ball_fwd = obs['ball_forward_m']
    ball_left = obs['ball_left_m']
    ball_visible = obs['ball_visible']
    ball_age = obs['ball_age_s']

    if obs['kicking']:
        return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': None}

    state = mem['state']
    kick_foot = mem['kick_foot']

    def ball_fresh():
        return ball_fwd is not None and (ball_age is None or ball_age < 2.0)

    def in_kick_zone():
        if ball_fwd is None:
            return False
        if ball_age is not None and ball_age > 0.6:
            return False
        in_fwd = 0.055 <= ball_fwd <= 0.105
        if kick_foot == 'left':
            in_lat = 0.015 <= ball_left <= 0.07
        else:
            in_lat = -0.07 <= ball_left <= -0.015
        return in_fwd and in_lat

    if state == 'SEARCH':
        vx = 0.25
        wz = 1.5
        head_down = 0.40 + 0.15 * math.sin(t * 1.2)
        
        if ball_visible and ball_fwd is not None:
            mem['kick_foot'] = 'left' if ball_left >= 0 else 'right'
            mem['state'] = 'APPROACH'
        
        return {'vx': vx, 'wz': wz, 'head_down': head_down, 'kick': None}

    if state == 'APPROACH':
        kick_foot = mem['kick_foot']
        
        if not ball_fresh():
            mem['state'] = 'SEARCH'
            return {'vx': 0.25, 'wz': 1.5, 'head_down': 0.45, 'kick': None}

        if ball_fwd < 0:
            wz = 1.5 if ball_left >= 0 else -1.5
            return {'vx': 0.15, 'wz': wz, 'head_down': 0.45, 'kick': None}

        if in_kick_zone():
            mem['state'] = 'STOP'
            mem['stop_start'] = t
            return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': None}

        if ball_fwd < 0.15:
            head_down = 0.55
        elif ball_fwd < 0.25:
            head_down = 0.50
        else:
            head_down = 0.45

        target_fwd = 0.08
        target_left = 0.04 if kick_foot == 'left' else -0.04

        # Aim at the position we need to reach for kick
        aim_fwd = ball_fwd - target_fwd
        aim_left = ball_left - target_left
        aim_angle = math.atan2(aim_left, max(aim_fwd, 0.05))
        
        if ball_fwd > 0.25:
            vx = 0.28
            wz = max(-1.5, min(1.5, aim_angle * 3.0))
        elif ball_fwd > 0.12:
            vx = 0.22
            wz = max(-1.0, min(1.0, aim_angle * 2.0))
        else:
            vx = 0.18
            wz = max(-0.6, min(0.6, aim_angle * 1.5))

        return {'vx': vx, 'wz': wz, 'head_down': head_down, 'kick': None}

    if state == 'STOP':
        if mem['stop_start'] and t - mem['stop_start'] >= 0.5:
            mem['state'] = 'KICK'
        return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': None}

    if state == 'KICK':
        mem['state'] = 'SEARCH'
        return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': mem['kick_foot']}

    return {'vx': 0, 'wz': 0, 'head_down': 0.4, 'kick': None}
