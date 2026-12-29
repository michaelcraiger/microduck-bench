import math

def act(obs, mem):
    if 'state' not in mem:
        mem['state'] = 'SEARCH'
        mem['stop_time'] = None
        mem['kick_foot'] = 'right'
        mem['state_start'] = 0.0

    vx = 0.0
    wz = 0.0
    head_down = 0.4
    kick = None

    state = mem['state']
    t = obs['time_s']

    if obs['kicking']:
        return {'vx': 0, 'wz': 0, 'head_down': 0, 'kick': None}

    ball_fwd = obs['ball_forward_m']
    ball_left = obs['ball_left_m']
    ball_visible = obs['ball_visible']
    ball_age = obs['ball_age_s']

    def ball_ok():
        return ball_fwd is not None and (ball_age is None or ball_age < 2.0)

    def set_state(s):
        mem['state'] = s
        mem['state_start'] = t

    if state == 'SEARCH':
        head_down = 0.55
        wz = 1.0
        if ball_visible and ball_fwd is not None:
            mem['kick_foot'] = 'left' if ball_left >= 0 else 'right'
            set_state('APPROACH')

    elif state == 'APPROACH':
        head_down = 0.45
        if not ball_ok():
            set_state('SEARCH')
            return {'vx': 0, 'wz': 1.0, 'head_down': 0.55, 'kick': None}
        
        if t - mem['state_start'] > 25:
            set_state('SEARCH')
            return {'vx': 0, 'wz': 1.0, 'head_down': 0.55, 'kick': None}

        ball_dist = math.sqrt(ball_fwd**2 + ball_left**2)
        ball_angle = math.atan2(ball_left, ball_fwd)
        
        if ball_fwd < 0:
            wz = 1.0 if ball_left >= 0 else -1.0
        elif abs(ball_angle) > 0.8:
            wz = 1.0 if ball_angle > 0 else -1.0
        elif ball_dist > 0.13:
            target_angle = 0.35 if mem['kick_foot'] == 'left' else -0.35
            angle_error = ball_angle - target_angle
            vx = min(0.2, max(0.1, ball_dist * 0.4))
            wz = angle_error * 2.0
            wz = max(-1.0, min(1.0, wz))
        else:
            set_state('POSITION')

    elif state == 'POSITION':
        head_down = 0.35
        if not ball_ok():
            set_state('SEARCH')
            return {'vx': 0, 'wz': 1.0, 'head_down': 0.55, 'kick': None}
        
        if t - mem['state_start'] > 15:
            set_state('SEARCH')
            return {'vx': 0, 'wz': 1.0, 'head_down': 0.55, 'kick': None}

        kick_foot = mem['kick_foot']
        target_fwd = 0.08
        target_left = 0.04 if kick_foot == 'left' else -0.04

        fwd_err = ball_fwd - target_fwd
        left_err = ball_left - target_left

        if kick_foot == 'left':
            in_lateral = 0.02 <= ball_left <= 0.065
        else:
            in_lateral = -0.065 <= ball_left <= -0.02
        in_fwd = 0.06 <= ball_fwd <= 0.10

        if in_fwd and in_lateral:
            set_state('STOP_FOR_KICK')
            mem['stop_time'] = t
        else:
            if abs(left_err) > 0.005:
                wz = left_err * 3.5
                wz = max(-0.5, min(0.5, wz))
            if abs(fwd_err) > 0.01:
                vx = fwd_err * 1.5
                vx = max(-0.1, min(0.1, vx))

    elif state == 'STOP_FOR_KICK':
        head_down = 0
        if mem['stop_time'] is not None and t - mem['stop_time'] >= 0.5:
            set_state('EXECUTE_KICK')

    elif state == 'EXECUTE_KICK':
        head_down = 0
        kick = mem['kick_foot']
        set_state('DONE')

    elif state == 'DONE':
        pass

    return {'vx': vx, 'wz': wz, 'head_down': head_down, 'kick': kick}
