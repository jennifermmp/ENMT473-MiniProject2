"""Pure pursuit path follower.  [STUDENT -- implement]

Algorithm
---------
1. Find the point on the path closest to the robot. Track progress along the
   path so the robot never "jumps back" to an earlier part of a path that
   passes close to itself.
2. Pick the carrot: the point a lookahead distance L further along the path
   (clamp to the path's end).
3. Express the carrot in the robot frame: (x_r, y_r) = to_robot_frame(pose, carrot).
4. Curvature of the arc through the robot and the carrot:
       kappa = 2 * y_r / (x_r^2 + y_r^2)
5. Command: v (your choice of speed policy), w = v * kappa.

Things you will need to handle (and discuss in the report)
-----------------------------------------------------------
* the carrot behind the robot (e.g. at the start) -> rotate in place first?
* tight curves: slow down? (the "regulated pure pursuit" variant does)
* the lookahead distance: fixed, or scaled with speed? Trade-off?
* slowing down as the end of the path approaches.

Stay within the TurtleBot3 limits: |v| <= 0.22 m/s, |w| <= 2.84 rad/s
(TurtleBot.set_cmd_vel clips anyway, but clipping w alone changes your curvature).

Put the carrot in self.debug["carrot"] so the map overlay can draw it.
"""

import math  # noqa: F401

import numpy as np  # noqa: F401

from ..geometry import to_robot_frame  # noqa: F401
from .base import PathFollower


class PurePursuit(PathFollower):
    name = "pure_pursuit"

    def __init__(self, v_desired=0.18, lookahead_time=1.6, lookahead_min=0.25,
                 lookahead_max=0.50, min_turn_radius=0.45, v_min=0.05,
                 approach_dist=0.5, rotate_threshold=math.radians(40),
                 w_rotate=1.2, w_max=1.8, **params):
        # Parameters arrive from config.FOLLOWERS["pure_pursuit"]; rename or
        # drop any you do not use.
        super().__init__(**params)
        self.v_desired = v_desired
        self.lookahead_time = lookahead_time
        self.lookahead_min = lookahead_min
        self.lookahead_max = lookahead_max
        self.min_turn_radius = min_turn_radius
        self.v_min = v_min
        self.approach_dist = approach_dist
        self.rotate_threshold = rotate_threshold
        self.w_rotate = w_rotate
        self.w_max = w_max

    def reset(self):
        """Called by set_path(): reset progress along the new path."""
        
        self.progress = 0.0
        self.debug = {}

    def compute(self, pose, scan, dt):
        """Return (v, w) for the current pose (x, y, theta)."""
        
        if self.path is None or len(self.path) == 0:
            return 0.0, 0.0

        points = np.asarray(self.path, dtype=float)
        position = np.asarray(pose[:2])

        # Calculate distances along the path
        segments = np.diff(points, axis=0)
        lengths = np.linalg.norm(segments, axis=1)

        cumulative = np.concatenate(
            ([0.0], np.cumsum(lengths))
        )

        total_length = cumulative[-1]

        # Find the closest point without moving backward
        best_distance = math.inf
        best_progress = self.progress

        for i in range(len(segments)):
            length = lengths[i]

            if length < 1e-9:
                continue

            if cumulative[i + 1] < self.progress:
                continue

            t = np.dot(
                position - points[i], segments[i]
            ) / length**2

            minimum_t = max(
                0.0, (self.progress - cumulative[i]) / length
            )

            t = float(np.clip(t, minimum_t, 1.0))

            closest = points[i] + t * segments[i]
            distance = np.linalg.norm(position - closest)

            progress = cumulative[i] + t * length

            if distance < best_distance:
                best_distance = distance
                best_progress = progress

        self.progress = max(self.progress, best_progress)

        # Calculate the lookahead distance
        lookahead = float(np.clip(
            self.v_desired * self.lookahead_time,
            self.lookahead_min,
            self.lookahead_max
        ))

        # Find the carrot along the path
        target = min(
            self.progress + lookahead, total_length
        )

        carrot = points[-1]

        for i in range(len(segments)):
            if lengths[i] < 1e-9:
                continue

            if cumulative[i + 1] >= target:
                t = (target - cumulative[i]) / lengths[i]
                carrot = points[i] + t * segments[i]
                break

        self.debug["carrot"] = tuple(carrot)

        # Convert the carrot to the robot frame
        x_r, y_r = to_robot_frame(pose, carrot)

        distance_squared = x_r**2 + y_r**2

        if distance_squared < 1e-9:
            return 0.0, 0.0

        heading_error = math.atan2(y_r, x_r)

        # Rotate first if the robot is facing away
        if abs(heading_error) > self.rotate_threshold:
            w = math.copysign(
                min(self.w_rotate, self.w_max),
                heading_error
            )

            return 0.0, w

        # Calculate curvature
        kappa = 2.0 * y_r / distance_squared

        v = min(self.v_desired, 0.22)

        # Slow down on tight curves
        if abs(kappa) > 1e-9:
            curve_speed = v / max(
                1.0, abs(kappa) * self.min_turn_radius
            )

            v = min(v, max(self.v_min, curve_speed))

        # Slow down near the goal
        goal_distance = np.linalg.norm(
            position - points[-1]
        )

        remaining = max(
            total_length - self.progress,
            goal_distance
        )

        if remaining < self.approach_dist:
            approach_speed = self.v_desired * (
                remaining / self.approach_dist
            )

            v = min(v, max(self.v_min, approach_speed))

        # Respect angular velocity limits
        w_limit = min(self.w_max, 2.84)

        if abs(kappa) > 1e-9:
            v = min(v, w_limit / abs(kappa))

        w = v * kappa

        return float(v), float(w)

