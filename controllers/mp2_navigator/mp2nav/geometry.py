"""Small 2-D geometry helpers shared by every module.  [PROVIDED]"""

import math

import numpy as np


def wrap_angle(a):
    """Wrap an angle to (-pi, pi]."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def dist(p, q):
    return math.hypot(q[0] - p[0], q[1] - p[1])


def to_robot_frame(pose, point):
    """Express a world-frame point (x, y) in the robot frame of pose (x, y, theta)."""
    x, y, th = pose
    dx, dy = point[0] - x, point[1] - y
    c, s = math.cos(th), math.sin(th)
    return (c * dx + s * dy, -s * dx + c * dy)


def to_world_frame(pose, point):
    """Express a robot-frame point in the world frame."""
    x, y, th = pose
    c, s = math.cos(th), math.sin(th)
    return (x + c * point[0] - s * point[1], y + s * point[0] + c * point[1])


def path_length(path):
    """Total length of a polyline given as a sequence of (x, y)."""
    if path is None or len(path) < 2:
        return 0.0
    p = np.asarray(path, dtype=float)
    return float(np.sum(np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))))


def resample_path(path, spacing):
    """Return points spaced `spacing` metres apart along the polyline."""
    p = np.asarray(path, dtype=float)
    if len(p) < 2:
        return p.copy()
    seg = np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-9:
        return p[:1].copy()
    n = max(2, int(math.ceil(s[-1] / spacing)) + 1)
    t = np.linspace(0.0, s[-1], n)
    return np.column_stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])])
