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

    def should_kick():
        if not ball_visible or ball_fwd is None:
            return False
        if ball_fwd > 0.20:
            return False
        if kick_foot == 'left':
            return 0.0 <= ball_left <= 0.09
        else:
            return -0.09 <= ball_left <= 0.0

    if state == 'SEARCH':
        vx = 0.2
        wz = 1.5
        head_down = 0.35 + 0.2 * math.sin(t * 1.5)

        if ball_visible and ball_fwd is not None:
            mem['kick_foot'] = 'left' if ball_left >= 0 else 'right'
            mem['state'] = 'APPROACH'

        return {'vx': vx, 'wz': wz, 'head_down': head_down, 'kick': None}

    elif state == 'APPROACH':
        if not ball_fresh():
            mem['state'] = 'SEARCH'
            return {'vx': 0.2, 'wz': 1.5, 'head_down': 0.45, 'kick': None}

        if should_kick():
            mem['state'] = 'STOPPING'
            mem['stop_start'] = t
            return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': None}

        head_down = 0.55 if ball_fwd < 0.25 else 0.45

        ball_angle = math.atan2(ball_left, ball_fwd)
        target_angle = 0.3 if kick_foot == 'left' else -0.3
        angle_error = ball_angle - target_angle

        if ball_fwd > 0.35:
            vx = 0.25
            wz = max(-1.5, min(1.5, angle_error * 2.5))
        elif ball_fwd > 0.22:
            vx = 0.18
            wz = max(-1.2, min(1.2, angle_error * 3))
        else:
            vx = 0.12
            wz = max(-0.8, min(0.8, angle_error * 3.5))

        return {'vx': vx, 'wz': wz, 'head_down': head_down, 'kick': None}

    elif state == 'STOPPING':
        if mem['stop_start'] and t - mem['stop_start'] >= 0.6:
            mem['state'] = 'KICK'
        return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': None}

    elif state == 'KICK':
        mem['state'] = 'SEARCH'
        return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': kick_foot}

    return {'vx': 0, 'wz': 0, 'head_down': 0.4, 'kick': None}
