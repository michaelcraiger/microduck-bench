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
        # Must walk forward to enable turning - gait doesn't turn when stationary
        vx = 0.2
        wz = 1.5  # Max turn rate
        # Vary head tilt to scan near and far
        phase = (t % 4.0) / 4.0
        head_down = 0.25 + 0.3 * phase  # Oscillate 0.25-0.55
        
        if ball_visible and ball_fwd is not None:
            mem['kick_foot'] = 'left' if ball_left >= 0 else 'right'
            set_state('APPROACH')

    elif state == 'APPROACH':
        head_down = 0.4
        if not ball_ok():
            set_state('SEARCH')
            return {'vx': 0.2, 'wz': 1.5, 'head_down': 0.4, 'kick': None}
        
        if t - mem['state_start'] > 20:
            set_state('SEARCH')
            return {'vx': 0.2, 'wz': 1.5, 'head_down': 0.4, 'kick': None}

        ball_dist = math.sqrt(ball_fwd**2 + ball_left**2)
        ball_angle = math.atan2(ball_left, ball_fwd)
        
        if ball_fwd < 0:
            vx = 0.1
            wz = 1.5 if ball_left >= 0 else -1.5
        elif abs(ball_angle) > 0.4:
            vx = 0.15
            wz = 1.5 if ball_angle > 0 else -1.5
        elif ball_dist > 0.18:
            target_angle = 0.25 if mem['kick_foot'] == 'left' else -0.25
            angle_error = ball_angle - target_angle
            vx = min(0.25, ball_dist * 0.6)
            wz = max(-1.5, min(1.5, angle_error * 3.0))
        else:
            set_state('POSITION')

    elif state == 'POSITION':
        head_down = 0.5
        if not ball_ok():
            set_state('SEARCH')
            return {'vx': 0.2, 'wz': 1.5, 'head_down': 0.4, 'kick': None}
        
        if t - mem['state_start'] > 12:
            set_state('SEARCH')
            return {'vx': 0.2, 'wz': 1.5, 'head_down': 0.4, 'kick': None}

        kick_foot = mem['kick_foot']
        target_fwd = 0.08
        target_left = 0.045 if kick_foot == 'left' else -0.045

        fwd_err = ball_fwd - target_fwd
        left_err = ball_left - target_left

        if kick_foot == 'left':
            in_lateral = 0.02 <= ball_left <= 0.065
        else:
            in_lateral = -0.065 <= ball_left <= -0.02
        in_fwd = 0.055 <= ball_fwd <= 0.105

        if in_fwd and in_lateral:
            set_state('STOP_FOR_KICK')
            mem['stop_time'] = t
        else:
            # Adjust position with small movements
            if abs(left_err) > 0.01:
                wz = max(-0.8, min(0.8, left_err * 5.0))
                vx = 0.08  # Need some forward motion to turn
            if abs(fwd_err) > 0.015:
                vx = max(-0.12, min(0.15, fwd_err * 2.5))

    elif state == 'STOP_FOR_KICK':
        head_down = 0
        vx = 0
        wz = 0
        if mem['stop_time'] is not None and t - mem['stop_time'] >= 0.6:
            set_state('EXECUTE_KICK')

    elif state == 'EXECUTE_KICK':
        head_down = 0
        kick = mem['kick_foot']
        set_state('DONE')

    elif state == 'DONE':
        pass

    return {'vx': vx, 'wz': wz, 'head_down': head_down, 'kick': kick}
