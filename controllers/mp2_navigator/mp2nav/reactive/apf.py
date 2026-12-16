"""Artificial potential field (APF) reactive planner.  [STUDENT -- implement]

Uses only the current pose, the goal and the laser scan -- no map.

Required pieces (handout, Code Deliverable 1)
---------------------------------------------
* attractive potential toward the goal (quadratic near the goal, conic far
  away is the usual choice -- the conic part keeps the force bounded),
* repulsive potential away from obstacles within an influence distance Q*,
  computed from the laser scan,
* the gradient (force) of the total field, and
* velocity commands (v, w) for a differential-drive robot derived from it.

Laser scan API (mp2nav/robot_interface.py, class LaserScan)
------------------------------------------------------------
    scan.ranges, scan.angles, scan.valid
    scan.points_base()          valid returns in the robot frame, (M, 2)
    scan.points_world(pose)     valid returns in the world frame, (M, 2)

Design questions to answer in your report: how do you turn hundreds of laser
returns into repulsive forces without a long wall swamping a small pillar?
How do you map a force vector to (v, w) for a robot that cannot move sideways?
What happens in the U-trap, and why?
"""

import math  # noqa: F401

import numpy as np  # noqa: F401

from ..geometry import wrap_angle  # noqa: F401


class APFPlanner:
    name = "apf"

    def __init__(self, zeta=1.0, d_star=1.0, eta=0.002, q_star=0.50,
                 robot_radius=0.105, v_max=0.18, w_max=1.8, **extra):
        # Parameter names follow Choset et al.: zeta (attractive gain), d_star
        # (quadratic-to-conic switch distance), eta (repulsive gain), q_star
        # (obstacle influence distance). They come from config.APF; add your
        # own there and they arrive in `extra`.
        self.zeta = zeta
        self.d_star = d_star
        self.eta = eta
        self.q_star = q_star
        self.robot_radius = robot_radius
        self.v_max = v_max
        self.w_max = w_max
        self.extra = extra

    def attractive_force(self, q, goal):
        """Negative gradient of U_att at position q (numpy array (2,))."""
        
        direction = np.asarray(goal) - q
        distance = np.linalg.norm(direction)

        if distance <= self.d_star:
            return self.zeta * direction

        return self.zeta * self.d_star * direction / distance

    def repulsive_force(self, q, obstacle_points):
        """Negative gradient of U_rep at q from world-frame obstacle points (M, 2)."""
        
        force = np.zeros(2)
        count = 0

        for obstacle in obstacle_points:
            direction = q - obstacle
            distance = np.linalg.norm(direction)

            if distance < 1e-6:
                continue

            clearance = max(distance - self.robot_radius, 0.01)

            if clearance < self.q_star:
                magnitude = (
                    self.eta
                    * (1.0 / clearance - 1.0 / self.q_star)
                    / clearance**2
                )

                force += magnitude * direction / distance
                count += 1

        if count > 0:
            force /= count

        return force

    def compute(self, pose, scan, goal):
        """Return (v, w) for pose (x, y, theta), a LaserScan and goal (x, y)."""

        x, y, theta = pose
        q = np.array([x, y])

        obstacle_points = scan.points_world(pose)

        f_att = self.attractive_force(q, goal)
        f_rep = self.repulsive_force(q, obstacle_points)

        total_force = f_att + f_rep
        magnitude = np.linalg.norm(total_force)

        if magnitude < 1e-6:
            return 0.0, 0.0

        desired_heading = math.atan2(
            total_force[1], total_force[0]
        )

        heading_error = wrap_angle(desired_heading - theta)

        w = float(np.clip(
            2.0 * heading_error,
            -self.w_max,
            self.w_max
        ))

        v = min(self.v_max, magnitude)
        v *= max(0.0, math.cos(heading_error))

        return float(v), w