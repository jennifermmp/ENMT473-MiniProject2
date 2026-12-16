"""Path-follower (local controller) interface.  [PROVIDED]

A path follower receives a global path once (set_path) and is then asked for a
velocity command every control step. It does not decide when the goal is
reached or when to replan -- that is the navigator's job.
"""


class PathFollower:
    name = "base"

    def __init__(self, **params):
        self.params = params
        self.path = None
        self.debug = {}            # e.g. {"carrot": (x, y)} -- drawn by the navigator

    def set_path(self, path):
        """path: list of (x, y) world points. Called after every (re)plan."""
        self.path = [tuple(p) for p in path] if path is not None else None
        self.reset()

    def reset(self):
        """Clear internal state (progress along the path, integrators, ...)."""

    def compute(self, pose, scan, dt):
        """Return (v, w) for the current pose (x, y, theta). scan may be ignored."""
        raise NotImplementedError
