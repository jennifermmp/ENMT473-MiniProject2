"""PID heading-control path follower.  [STUDENT -- BONUS]

Track a carrot on the path (as in pure pursuit) but steer with a PID loop on
the heading error e = atan2(y_r, x_r) instead of the pure-pursuit arc:

    w = Kp e + Ki integral(e) + Kd de/dt        (clamp the integral: anti-windup)
    v = some function of e (slow down when misaligned)

Compare it with pure pursuit in your report (tracking error, smoothness).
Select it with the 'I' key in interactive mode or --follower=pid in batch mode.
"""

from .base import PathFollower


class PIDFollower(PathFollower):
    name = "pid"

    def __init__(self, v_desired=0.18, lookahead=0.35, kp=2.2, ki=0.05, kd=0.15,
                 i_limit=0.5, w_max=1.8, approach_dist=0.5, v_min=0.04, **params):
        super().__init__(**params)
        self.v_desired = v_desired
        self.lookahead = lookahead
        self.kp, self.ki, self.kd = kp, ki, kd
        self.i_limit = i_limit
        self.w_max = w_max
        self.approach_dist = approach_dist
        self.v_min = v_min

    def reset(self):
        # TODO
        pass

    def compute(self, pose, scan, dt):
        # TODO
        return 0.0, 0.0
