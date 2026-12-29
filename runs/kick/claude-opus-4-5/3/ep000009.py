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
        if ball_age is not None and ball_age > 0.5:
            return False
        in_fwd = 0.055 <= ball_fwd <= 0.105
        if kick_foot == 'left':
            in_lat = 0.015 <= ball_left <= 0.07
        else:
            in_lat = -0.07 <= ball_left <= -0.015
        return in_fwd and in_lat

    if state == 'SEARCH':
        head_down = 0.35 + 0.2 * math.sin(t * 1.0)
        if ball_visible and ball_fwd is not None:
            mem['kick_foot'] = 'left' if ball_left >= 0 else 'right'
            mem['state'] = 'APPROACH'
        return {'vx': 0.12, 'wz': 1.0, 'head_down': head_down, 'kick': None}

    if state == 'APPROACH':
        kick_foot = mem['kick_foot']
        
        if not ball_fresh():
            mem['state'] = 'SEARCH'
            return {'vx': 0.12, 'wz': 1.0, 'head_down': 0.5, 'kick': None}

        if ball_fwd is not None and ball_fwd < 0:
            wz = 1.5 if (ball_left is None or ball_left >= 0) else -1.5
            return {'vx': 0.1, 'wz': wz, 'head_down': 0.4, 'kick': None}

        if in_kick_zone():
            mem['state'] = 'STOP'
            mem['stop_start'] = t
            return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': None}

        if ball_fwd < 0.12:
            head_down = 0.6
        elif ball_fwd < 0.20:
            head_down = 0.58
        elif ball_fwd < 0.35:
            head_down = 0.52
        else:
            head_down = 0.45

        target_left = 0.042 if kick_foot == 'left' else -0.042

        if ball_fwd > 0.30:
            ball_angle = math.atan2(ball_left, ball_fwd)
            target_angle = 0.08 if kick_foot == 'left' else -0.08
            angle_error = ball_angle - target_angle
            vx = 0.25
            wz = max(-1.5, min(1.5, angle_error * 2.5))
        elif ball_fwd > 0.12:
            left_error = ball_left - target_left
            vx = 0.10
            wz = max(-0.8, min(0.8, left_error * 5.0))
        else:
            left_error = ball_left - target_left
            vx = 0.06
            wz = max(-0.5, min(0.5, left_error * 4.0))

        return {'vx': vx, 'wz': wz, 'head_down': head_down, 'kick': None}

    if state == 'STOP':
        if mem['stop_start'] and t - mem['stop_start'] >= 0.6:
            mem['state'] = 'KICK'
        return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': None}

    if state == 'KICK':
        mem['state'] = 'SEARCH'
        return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': mem['kick_foot']}

    return {'vx': 0, 'wz': 0, 'head_down': 0.4, 'kick': None}
