"""Trial logging and comparison metrics.

TrialRecorder  [PROVIDED]  logs one navigation attempt (trajectory, commands,
                           plan) and writes CSV files under logs/.
compute_*      [STUDENT]   the comparison metrics required by the handout:
                           path length, time to goal, smoothness.
"""

import csv
import math
import os

import numpy as np

from .geometry import path_length, resample_path  # noqa: F401

RESULT_COLUMNS = [
    "world", "trial", "expect", "planner", "follower", "repeat", "seed",
    "status", "reason", "success",
    "time_to_goal_s", "planning_time_ms", "replans",
    "planned_length_m", "executed_length_m", "straight_line_m",
    "planned_mean_abs_curvature", "executed_mean_abs_curvature",
    "angular_velocity_std", "angular_accel_rms",
    "min_clearance_m", "final_goal_error_m",
]


# ============================================================================
# Metrics  [STUDENT]
# ============================================================================
def compute_path_length(points):
    """Length (m) of a polyline [(x, y), ...]."""
    
    if points is None or len(points) < 2:
        return 0.0

    return float(path_length(points))


def compute_mean_abs_curvature(points, spacing=0.05):
    """Mean |curvature| (1/m) of a polyline [(x, y), ...].

    Hint: resample at a fixed arc-length spacing first (geometry.resample_path)
    so the value does not depend on how densely the path is sampled, then use
    the heading change per unit length between consecutive segments.
    """
    if points is None or len(points) < 3:
        return 0.0

    sampled = resample_path(points, spacing)

    if len(sampled) < 3:
        return 0.0

    segments = np.diff(sampled, axis=0)
    lengths = np.linalg.norm(segments, axis=1)

    valid = lengths > 1e-9
    segments = segments[valid]
    lengths = lengths[valid]

    if len(segments) < 2:
        return 0.0

    headings = np.arctan2(
        segments[:, 1], segments[:, 0]
    )

    headings = np.unwrap(headings)
    heading_changes = np.diff(headings)

    distances = (lengths[:-1] + lengths[1:]) / 2.0

    curvature = np.abs(heading_changes / distances)

    return float(np.mean(curvature))


def compute_angular_velocity_stats(times, thetas):
    """Return (std of angular velocity [rad/s], RMS angular acceleration [rad/s^2])
    from the robot's actual yaw history. Mind the +-pi wrap (np.unwrap)."""

    if len(times) < 2:
        return float("nan"), float("nan")

    times = np.asarray(times, dtype=float)
    thetas = np.unwrap(np.asarray(thetas, dtype=float))

    dt = np.diff(times)
    dtheta = np.diff(thetas)

    valid = dt > 1e-9

    if not np.any(valid):
        return float("nan"), float("nan")

    angular_velocity = dtheta[valid] / dt[valid]

    std_w = float(np.std(angular_velocity))

    if len(angular_velocity) < 2:
        return std_w, float("nan")

    mid_times = (times[:-1] + times[1:]) / 2.0
    mid_times = mid_times[valid]

    dt_accel = np.diff(mid_times)
    dw = np.diff(angular_velocity)

    valid_accel = dt_accel > 1e-9

    if not np.any(valid_accel):
        return std_w, float("nan")

    angular_acceleration = (
        dw[valid_accel] / dt_accel[valid_accel]
    )

    rms_a = float(np.sqrt(
        np.mean(angular_acceleration**2)
    ))

    return std_w, rms_a

# ============================================================================
# Recorder  [PROVIDED]
# ============================================================================
class TrialRecorder:
    """Collects everything about one navigation attempt."""

    def __init__(self, log_dir, world):
        self.log_dir = log_dir
        self.world = world
        os.makedirs(os.path.join(log_dir, "traj"), exist_ok=True)
        self.active = False

    def start(self, t0, start_pose, goal, planner, follower, trial="interactive",
              expect="reach", repeat=0, seed=None):
        self.meta = dict(world=self.world, trial=trial, expect=expect, planner=planner,
                         follower=follower, repeat=repeat, seed=seed)
        self.t0 = t0
        self.goal = goal
        self.start_pose = start_pose
        self.rows = []               # t, x, y, th (true), v_cmd, w_cmd, clearance
        self.plan = None
        self.planning_time = 0.0
        self.replans = 0
        self.active = True

    def log(self, t, true_pose, cmd, clearance):
        if self.active:
            self.rows.append((t - self.t0, true_pose[0], true_pose[1], true_pose[2],
                              cmd[0], cmd[1], clearance))

    def log_plan(self, path, planning_time_s, is_replan=False):
        """Call every time a global plan is produced (planning time in seconds)."""
        if not self.active:
            return
        if self.plan is None:
            self.plan = path
        if is_replan:
            self.replans += 1
        self.planning_time += planning_time_s

    def finish(self, status, reason=""):
        """Close the trial, compute metrics, write CSVs; returns the result row."""
        self.active = False
        rows = np.array(self.rows) if self.rows else np.zeros((0, 7))
        traj = rows[:, 1:3] if len(rows) else np.zeros((0, 2))
        succeeded = status == "SUCCEEDED"
        correct = succeeded if self.meta["expect"] == "reach" else status == "UNREACHABLE"
        std_w, rms_a = compute_angular_velocity_stats(rows[:, 0], rows[:, 3]) if len(rows) else (float("nan"),) * 2
        final_err = math.hypot(traj[-1, 0] - self.goal[0], traj[-1, 1] - self.goal[1]) if len(traj) else float("nan")
        res = dict(self.meta)
        res.update(
            status=status, reason=reason, success=int(correct),
            time_to_goal_s=round(rows[-1, 0], 3) if (succeeded and len(rows)) else float("nan"),
            planning_time_ms=round(1000.0 * self.planning_time, 2),
            replans=self.replans,
            planned_length_m=round(compute_path_length(self.plan), 3) if self.plan is not None else float("nan"),
            executed_length_m=round(compute_path_length(traj), 3),
            straight_line_m=round(math.hypot(self.goal[0] - self.start_pose[0], self.goal[1] - self.start_pose[1]), 3),
            planned_mean_abs_curvature=round(compute_mean_abs_curvature(self.plan), 4) if self.plan is not None else float("nan"),
            executed_mean_abs_curvature=round(compute_mean_abs_curvature(traj), 4),
            angular_velocity_std=round(std_w, 4),
            angular_accel_rms=round(rms_a, 4),
            min_clearance_m=round(float(rows[:, 6].min()), 3) if len(rows) else float("nan"),
            final_goal_error_m=round(final_err, 3),
        )
        self._write(res, rows)
        return res

    def _write(self, res, rows):
        tag = "%s_%s_%s_%s_r%d" % (res["world"], res["trial"], res["planner"], res["follower"], res["repeat"])
        with open(os.path.join(self.log_dir, "traj", tag + ".csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "x", "y", "theta", "v_cmd", "w_cmd", "clearance"])
            w.writerows(np.round(rows, 4).tolist())
        if self.plan is not None:
            with open(os.path.join(self.log_dir, "traj", tag + "_plan.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["x", "y"])
                w.writerows(np.round(np.asarray(self.plan), 4).tolist())
        path = os.path.join(self.log_dir, "%s_results.csv" % res["world"])
        new = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
            if new:
                w.writeheader()
            w.writerow({k: res.get(k, "") for k in RESULT_COLUMNS})
