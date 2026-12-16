"""Hybrid follower: APF chasing a carrot on the global path.  [STUDENT -- BONUS]

Make the local controller obstacle-aware: use your
APFPlanner with a carrot a fixed distance ahead on the global path as its
attractive goal, so the robot reacts to the laser scan while the global plan
leads it out of the local minima that defeat pure APF.

Select it with the 'H' key in interactive mode or --follower=apf in batch mode.
"""

from .base import PathFollower
from ..reactive.apf import APFPlanner


class APFFollower(PathFollower):
    name = "apf"

    def __init__(self, lookahead=0.6, **apf_params):
        super().__init__()
        self.lookahead = lookahead
        self.apf = APFPlanner(**apf_params)

    def reset(self):
        # TODO
        pass

    def compute(self, pose, scan, dt):
        # TODO
        return 0.0, 0.0
