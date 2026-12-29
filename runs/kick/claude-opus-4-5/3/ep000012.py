import math

def act(obs, mem):
    if 'state' not in mem:
        mem['state'] = 'SEARCH'
        mem['kick_foot'] = 'right'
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
        if ball_age is not None and ball_age > 0.4:
            return False
        in_fwd = 0.06 <= ball_fwd <= 0.10
        if kick_foot == 'left':
            in_lat = 0.02 <= ball_left <= 0.065
        else:
            in_lat = -0.065 <= ball_left <= -0.02
        return in_fwd and in_lat

    if state == 'SEARCH':
        vx = 0.20
        wz = 1.5
        head_down = 0.45
        
        if ball_visible and ball_fwd is not None:
            mem['kick_foot'] = 'left' if ball_left >= 0 else 'right'
            mem['state'] = 'APPROACH'
        
        return {'vx': vx, 'wz': wz, 'head_down': head_down, 'kick': None}

    if state == 'APPROACH':
        kick_foot = mem['kick_foot']
        
        if not ball_fresh():
            mem['state'] = 'SEARCH'
            return {'vx': 0.20, 'wz': 1.5, 'head_down': 0.45, 'kick': None}

        if ball_fwd < 0:
            wz = 1.5 if ball_left >= 0 else -1.5
            return {'vx': 0.18, 'wz': wz, 'head_down': 0.45, 'kick': None}

        if in_kick_zone():
            mem['state'] = 'STOP'
            mem['stop_start'] = t
            return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': None}

        if ball_fwd < 0.15:
            head_down = 0.55
        elif ball_fwd < 0.30:
            head_down = 0.50
        else:
            head_down = 0.45

        target_left = 0.04 if kick_foot == 'left' else -0.04
        left_error = ball_left - target_left

        if ball_fwd > 0.30:
            ball_angle = math.atan2(ball_left, ball_fwd)
            target_angle = math.atan2(target_left, 0.25)
            angle_error = ball_angle - target_angle
            vx = 0.25
            wz = max(-1.5, min(1.5, angle_error * 3.0))
        elif ball_fwd > 0.15:
            vx = 0.18
            wz = max(-1.2, min(1.2, left_error * 6.0))
        else:
            vx = 0.12
            wz = max(-0.8, min(0.8, left_error * 8.0))

        return {'vx': vx, 'wz': wz, 'head_down': head_down, 'kick': None}

    if state == 'STOP':
        if mem['stop_start'] and t - mem['stop_start'] >= 0.5:
            mem['state'] = 'KICK'
        return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': None}

    if state == 'KICK':
        mem['state'] = 'SEARCH'
        return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': mem['kick_foot']}

    return {'vx': 0, 'wz': 0, 'head_down': 0.4, 'kick': None}
