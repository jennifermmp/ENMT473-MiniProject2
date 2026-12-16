"""TurtleBot3 Burger interface for Webots.  [PROVIDED]

Everything your code needs from the robot:

    TurtleBot.get_pose()         (x, y, theta) of the robot in the world frame
    TurtleBot.get_scan()         latest laser scan -> LaserScan
    TurtleBot.set_cmd_vel(v, w)  forward speed (m/s) and turn rate (rad/s)
    TurtleBot.get_goal_marker()  (x, y) of the red GOAL marker in the 3-D view
    TurtleBot.time               simulation time (s)

The pose is read directly from the simulator (the robot runs as a Webots
*supervisor*), so it is exact: localization is not part of this project. Set
`pose_noise` to add Gaussian error if you want to see how your stack copes
with an imperfect pose.
"""

import math

import numpy as np

from .geometry import to_world_frame


class LaserScan:
    """A 2-D laser scan: one distance reading per degree around the robot.

    Attributes
    ----------
    ranges : (N,) array, metres; ``inf`` where the beam hit nothing in range.
    angles : (N,) array, radians, increasing counter-clockwise in the *lidar*
             frame (0 = straight ahead, +pi/2 = robot's left).
    range_min, range_max : sensor limits (0.12 m, 3.5 m for the LDS-01).
    lidar_offset : (x, y) of the lidar in the robot base frame.
    """

    def __init__(self, ranges, angles, range_min, range_max, lidar_offset):
        self.ranges = ranges
        self.angles = angles
        self.range_min = range_min
        self.range_max = range_max
        self.lidar_offset = lidar_offset

    @property
    def valid(self):
        """Boolean mask of beams that returned a usable range."""
        r = self.ranges
        return np.isfinite(r) & (r >= self.range_min) & (r < self.range_max)

    def points_base(self):
        """(M, 2) array of valid returns in the robot base frame."""
        m = self.valid
        r, a = self.ranges[m], self.angles[m]
        return np.column_stack([self.lidar_offset[0] + r * np.cos(a),
                                self.lidar_offset[1] + r * np.sin(a)])

    def points_world(self, pose):
        """(M, 2) array of valid returns in the world frame, given robot pose."""
        pb = self.points_base()
        x, y, th = pose
        c, s = math.cos(th), math.sin(th)
        return np.column_stack([x + c * pb[:, 0] - s * pb[:, 1],
                                y + s * pb[:, 0] + c * pb[:, 1]])


class TurtleBot:
    """Thin wrapper around the Webots TurtleBot3Burger PROTO."""

    WHEEL_RADIUS = 0.033      # m
    WHEEL_BASE = 0.160        # m, distance between wheel contact points
    MAX_WHEEL_SPEED = 6.67    # rad/s (PROTO limit)
    V_MAX = 0.22              # m/s   (TurtleBot3 Burger spec)
    W_MAX = 2.84              # rad/s (TurtleBot3 Burger spec)
    RADIUS = 0.105            # m, circumscribed footprint radius about the wheel axis
    LIDAR_OFFSET = (-0.03, 0.0)

    def __init__(self, supervisor, pose_noise=(0.0, 0.0), seed=None):
        self.sv = supervisor
        self.dt_ms = int(supervisor.getBasicTimeStep())
        self.dt = self.dt_ms / 1000.0
        self.node = supervisor.getSelf()
        self.goal_node = supervisor.getFromDef("GOAL")
        self._tr = self.node.getField("translation")
        self._rot = self.node.getField("rotation")

        self.lidar = supervisor.getDevice("LDS-01")
        self.lidar.enable(self.dt_ms)
        self._n_beams = self.lidar.getHorizontalResolution()
        fov = self.lidar.getFov()
        # Webots orders the range image clockwise starting from the back of
        # the sensor: index 0 -> +pi, N/4 -> +pi/2 (left), N/2 -> 0 (front).
        # We reverse it so angles increase counter-clockwise (the usual convention).
        raw_angles = math.pi - np.arange(self._n_beams) * fov / self._n_beams
        self._order = np.argsort(np.vectorize(lambda a: (a + math.pi) % (2 * math.pi) - math.pi)(raw_angles))
        self._angles = ((raw_angles + math.pi) % (2 * math.pi) - math.pi)[self._order]

        # spin the lidar turret for looks only (no effect on the measurements)
        for name, speed in (("LDS-01_main_motor", 30.0), ("LDS-01_secondary_motor", 60.0)):
            m = supervisor.getDevice(name)
            if m is not None:
                m.setPosition(float("inf"))
                m.setVelocity(speed)

        self.left = supervisor.getDevice("left wheel motor")
        self.right = supervisor.getDevice("right wheel motor")
        for m in (self.left, self.right):
            m.setPosition(float("inf"))
            m.setVelocity(0.0)

        self.keyboard = supervisor.getKeyboard()
        self.keyboard.enable(self.dt_ms)

        try:  # Webots >= R2023b
            self.node.enableContactPointsTracking(self.dt_ms, True)
        except AttributeError:
            pass

        self.pose_noise = pose_noise
        self._rng = np.random.default_rng(seed)
        self.cmd = (0.0, 0.0)

    # ------------------------------------------------------------------ time
    def step(self):
        """Advance the simulation one control period. False when Webots quits."""
        return self.sv.step(self.dt_ms) != -1

    @property
    def time(self):
        """Simulation time in seconds."""
        return self.sv.getTime()

    # ------------------------------------------------------------------ pose
    def get_true_pose(self):
        """Ground-truth (x, y, theta) of the base, straight from the simulator."""
        p = self.node.getPosition()
        R = self.node.getOrientation()
        return (p[0], p[1], math.atan2(R[3], R[0]))

    def get_pose(self):
        """Pose estimate (x, y, theta): ground truth plus optional Gaussian noise.

        This is what your navigation stack should use -- it plays the role of
        the localization module's output.
        """
        x, y, th = self.get_true_pose()
        sxy, sth = self.pose_noise
        if sxy > 0.0 or sth > 0.0:
            x += self._rng.normal(0.0, sxy)
            y += self._rng.normal(0.0, sxy)
            th += self._rng.normal(0.0, sth)
        return (x, y, th)

    def reset_pose(self, x, y, theta):
        """Teleport the robot (used between batch trials and by the 'R' key)."""
        self.stop()
        self._tr.setSFVec3f([x, y, 0.0])
        self._rot.setSFRotation([0.0, 0.0, 1.0, theta])
        self.node.resetPhysics()

    # ------------------------------------------------------------------ scan
    def get_scan(self):
        """Latest LDS-01 scan as a LaserScan (see class docstring)."""
        r = np.asarray(self.lidar.getRangeImage(), dtype=float)[self._order]
        return LaserScan(r, self._angles, self.lidar.getMinRange(),
                         self.lidar.getMaxRange(), self.LIDAR_OFFSET)

    # ------------------------------------------------------------- actuation
    def set_cmd_vel(self, v, w):
        """Command the robot's forward speed v (m/s) and turn rate w (rad/s).

        Commands are clipped to the TurtleBot3 limits; if a wheel would exceed
        its speed limit, both wheels are scaled down together so the commanded
        curvature is preserved.
        """
        v = max(-self.V_MAX, min(self.V_MAX, float(v)))
        w = max(-self.W_MAX, min(self.W_MAX, float(w)))
        wl = (v - 0.5 * self.WHEEL_BASE * w) / self.WHEEL_RADIUS
        wr = (v + 0.5 * self.WHEEL_BASE * w) / self.WHEEL_RADIUS
        k = max(abs(wl), abs(wr)) / self.MAX_WHEEL_SPEED
        if k > 1.0:
            wl, wr = wl / k, wr / k
        self.left.setVelocity(wl)
        self.right.setVelocity(wr)
        self.cmd = ((wl + wr) * 0.5 * self.WHEEL_RADIUS,
                    (wr - wl) * self.WHEEL_RADIUS / self.WHEEL_BASE)

    def stop(self):
        self.set_cmd_vel(0.0, 0.0)

    # ---------------------------------------------------------------- safety
    def in_collision(self):
        """True if any part of the robot touches something other than the floor."""
        try:
            pts = self.node.getContactPoints(True)
        except Exception:
            return False
        return any(cp.getPoint()[2] > 0.012 for cp in pts)

    # ------------------------------------------------------------------ goal
    def get_goal_marker(self):
        """(x, y) of the red GOAL marker in the world, or None if absent."""
        if self.goal_node is None:
            return None
        p = self.goal_node.getPosition()
        return (p[0], p[1])

    def set_goal_marker(self, x, y):
        if self.goal_node is not None:
            self.goal_node.getField("translation").setSFVec3f([x, y, 0.0])

    # -------------------------------------------------------------- keyboard
    def get_key(self):
        """Next pressed key as an upper-case character, or None."""
        k = self.keyboard.getKey()
        if k < 0:
            return None
        k &= 0xFFFF
        return chr(k).upper() if 32 <= k < 127 else None


def body_to_world(pose, pts):
    """Convenience: transform a list of robot-frame points to the world frame."""
    return [to_world_frame(pose, p) for p in pts]
