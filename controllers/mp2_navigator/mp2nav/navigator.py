"""Navigator: the supervisory layer of the planning hierarchy.  [STUDENT -- complete tick()]

Responsibilities (from the handout):
  * receive the latest robot pose and the goal pose
  * call and manage the selected planner (global planner + local controller,
    or the reactive APF planner on its own)
  * send waypoints / velocity commands to the controller
  * log performance metrics

State machine
-------------

            set_goal()
    IDLE ---------------> PLANNING --(plan ok)--> FOLLOWING --(goal reached)--> SUCCEEDED
                            |   ^                    |
            (no path) ------+   +----(replan)--------+  (off path / no progress)
                |                                    |
                v                                    v
             FAILED  <---------------- (stuck, timeout, collision)

    planner == "apf":  IDLE --> REACTIVE --(goal reached)--> SUCCEEDED
                                  |--(stuck, timeout, collision)--> FAILED

Outcome codes written to the results CSV:
  SUCCEEDED    within goal_tolerance of the goal
  UNREACHABLE  the global planner reported no path (or goal/start occupied)
  STUCK        no progress for stuck_time seconds and no recovery left
  TIMEOUT      mission took longer than its time budget
  COLLISION    the robot touched an obstacle (if abort_on_collision)
"""

import math  # noqa: F401
import time  # noqa: F401

import numpy as np  # noqa: F401

from .geometry import dist

IDLE, PLANNING, FOLLOWING, REACTIVE, SUCCEEDED, FAILED = (
    "IDLE", "PLANNING", "FOLLOWING", "REACTIVE", "SUCCEEDED", "FAILED")
TERMINAL = (IDLE, SUCCEEDED, FAILED)


class Navigator:
    def __init__(self, robot, costmap, planners, followers, reactive, params,
                 recorder=None, viz=None, overlay=None):
        self.robot = robot
        self.costmap = costmap
        self.planners = planners          # {"astar": AStarPlanner, "rrt": ..., "rrtstar": ...}
        self.followers = followers        # {"pure_pursuit": PurePursuit, "pid": ..., "apf": ...}
        self.reactive = reactive          # APFPlanner
        self.p = params
        self.recorder = recorder
        self.viz = viz
        self.overlay = overlay
        self.state = IDLE
        self.goal = None
        self.result = None
        self.status_text = ""
        self.trail = []
        self._step = 0

    # ===================================================================
    # mission bookkeeping  [PROVIDED in the starter code]
    # ===================================================================
    def set_goal(self, goal, planner="astar", follower="pure_pursuit", trial_meta=None):
        """Start a new navigation mission toward goal = (x, y)."""
        if self.state not in TERMINAL:
            self.abort("CANCELLED", "new goal received")
        self.goal = (float(goal[0]), float(goal[1]))
        self.planner_name = planner
        self.follower_name = follower if planner != "apf" else "-"
        self.t_start = self.robot.time
        self.start_pose = self.robot.get_true_pose()
        self.result = None
        self.path = None
        self.replans = 0
        self.collisions = 0
        straight = dist(self.start_pose, self.goal)
        self.timeout = self.p["timeout_base_s"] + self.p["timeout_per_m_s"] * straight
        self.trail = [self.start_pose[:2]]
        if self.viz:
            self.viz.clear_plan()
            self.viz.reset_trail()
        if self.overlay:
            self.overlay.set_plan(None)
        if self.recorder:
            meta = dict(trial="interactive", expect="reach", repeat=0, seed=None)
            meta.update(trial_meta or {})
            self.recorder.start(self.t_start, self.start_pose, self.goal, planner,
                                self.follower_name, **meta)
        self.state = REACTIVE if planner == "apf" else PLANNING
        self._say("goal (%.2f, %.2f) with %s%s" % (self.goal[0], self.goal[1], planner,
                  "" if planner == "apf" else " + " + follower))

    def abort(self, status, reason=""):
        """Stop the robot and close the mission with an outcome code."""
        self.robot.stop()
        self.state = SUCCEEDED if status == "SUCCEEDED" else FAILED
        if self.recorder and self.recorder.active:
            self.result = self.recorder.finish(status, reason)
        else:
            self.result = {"status": status, "reason": reason}
        self._say("%s %s" % (status, ("(" + reason + ")") if reason else ""))

    @property
    def done(self):
        return self.state in TERMINAL

    def _say(self, msg):
        self.status_text = msg
        print("[navigator %7.2fs] %s" % (self.robot.time, msg), flush=True)

    # ===================================================================
    # state machine  [STUDENT]
    # ===================================================================
    def tick(self):
        """Run one control step. Called once per simulation step.

        Implement the state machine in the module docstring. Each call:
          * terminal states (IDLE / SUCCEEDED / FAILED): stop the robot
          * PLANNING : call self.planners[self.planner_name].plan(pose[:2], self.goal);
                       on failure -> self.abort("UNREACHABLE", result.status);
                       on success -> give the path to
                       self.followers[self.follower_name].set_path(path) and go to FOLLOWING
          * FOLLOWING: v, w from the follower; REACTIVE: v, w from self.reactive.compute()
          * both: check goal reached (self.p["goal_tolerance"]), collision
            (self.robot.in_collision()), timeout (self.timeout), lack of progress
            (self.p["stuck_time_s"], self.p["progress_epsilon"]) and, when
            following, deviation from the path (self.p["max_deviation"]) ->
            replan up to self.p["max_replans"] times
          * send the command with self.robot.set_cmd_vel(v, w)

        Metrics logging -- call these so the batch runner can score your trials:
            self.recorder.log_plan(path_or_None, planning_time_s, is_replan)   after each plan
            self.recorder.log(t, true_pose, self.robot.cmd, clearance)          each FOLLOWING/REACTIVE step
              (true_pose = self.robot.get_true_pose(),
               clearance = self.costmap.clearance(true_pose[0], true_pose[1]))
        Finish every mission with self.abort(status, reason); status is one of
        SUCCEEDED, UNREACHABLE, STUCK, TIMEOUT, COLLISION.

        Visualisation (optional but needed for a good video):
            self.viz.draw_path(path, self.planner_name)
            self.viz.draw_tree(result.info["tree_edges"])
            self.overlay.set_plan(path, tree_edges, self.planner_name)
            self._draw(pose, scan, carrot)        # trail + map overlay, every step
        """
        if self.state in TERMINAL:
            self.robot.stop()
            self._draw(self.robot.get_true_pose(), None)
            return self.state

        pose = self.robot.get_pose()
        true_pose = self.robot.get_true_pose()
        scan = self.robot.get_scan()
        t = self.robot.time

        goal_distance = dist(pose, self.goal)

        clearance = self.costmap.clearance(
            true_pose[0], true_pose[1]
        )

        # Initialize progress tracking for a new mission
        if getattr(self, "_progress_mission", None) is not self.trail:
            self._progress_mission = self.trail
            self._progress_pose = pose[:2]
            self._progress_time = t

        # Check whether the robot has collided
        if self.robot.in_collision():
            if self.p["abort_on_collision"]:
                self.abort("COLLISION", "robot touched obstacle")
                self._draw(pose, scan)
                return self.state

        # Check whether the goal has been reached
        if goal_distance <= self.p["goal_tolerance"]:
            if self.recorder:
                self.recorder.log(
                    t, true_pose, self.robot.cmd, clearance
                )

            self.abort("SUCCEEDED", "goal reached")
            self._draw(pose, scan)
            return self.state

        # Check the mission time limit
        if t - self.t_start >= self.timeout:
            self.abort("TIMEOUT", "time budget exceeded")
            self._draw(pose, scan)
            return self.state

        # Reject goals inside obstacles
        if not self.costmap.is_free(*self.goal):
            self.abort("UNREACHABLE", "goal occupied")
            self._draw(pose, scan)
            return self.state

        # PLANNING STATE
        if self.state == PLANNING:

            self.robot.stop()

            planner = self.planners[self.planner_name]

            start_time = time.perf_counter()

            result = planner.plan(
                pose[:2], self.goal
            )

            planning_time = (
                time.perf_counter() - start_time
            )

            if self.recorder:
                self.recorder.log_plan(
                    result.path,
                    planning_time,
                    self.replans > 0
                )

            # Draw the RRT or RRT* tree
            tree_edges = result.info.get("tree_edges", [])

            if self.viz and self.p["draw_tree"]:
                if tree_edges:
                    self.viz.draw_tree(tree_edges)

            # Check whether planning succeeded
            if not result.ok:
                self.abort(
                    "UNREACHABLE", str(result.status)
                )

                self._draw(pose, scan)
                return self.state

            self.path = result.path

            # Give the path to the local controller
            follower = self.followers[self.follower_name]
            follower.set_path(self.path)

            if self.viz:
                self.viz.draw_path(
                    self.path, self.planner_name
                )

            if self.overlay:
                self.overlay.set_plan(
                    self.path,
                    tree_edges,
                    self.planner_name
                )

            self._progress_pose = pose[:2]
            self._progress_time = t

            self.state = FOLLOWING
            self._say("path found; following")

        # Check whether the robot is making progress
        movement = dist(pose, self._progress_pose)

        if movement >= self.p["progress_epsilon"]:
            self._progress_pose = pose[:2]
            self._progress_time = t

        stuck = (
            t - self._progress_time
            >= self.p["stuck_time_s"]
        )

        carrot = None

        # FOLLOWING STATE
        if self.state == FOLLOWING:

            # Calculate the distance from the planned path
            position = np.asarray(pose[:2])
            points = np.asarray(self.path)

            deviation = math.inf

            for i in range(len(points) - 1):
                a = points[i]
                b = points[i + 1]

                segment = b - a
                length_squared = np.dot(segment, segment)

                if length_squared < 1e-9:
                    closest = a
                else:
                    u = np.dot(
                        position - a, segment
                    ) / length_squared

                    u = np.clip(u, 0.0, 1.0)
                    closest = a + u * segment

                deviation = min(
                    deviation,
                    np.linalg.norm(position - closest)
                )

            off_path = (
                deviation > self.p["max_deviation"]
            )

            # Replan if stuck or too far from the path
            if stuck or off_path:

                if self.replans < self.p["max_replans"]:
                    self.replans += 1
                    self.state = PLANNING

                    self.robot.stop()
                    self._say("replanning")

                    self._draw(pose, scan)
                    return self.state

                self.abort(
                    "STUCK", "recovery limit reached"
                )

                self._draw(pose, scan)
                return self.state

            follower = self.followers[self.follower_name]

            v, w = follower.compute(
                pose, scan, self.robot.dt
            )

            carrot = follower.debug.get("carrot")

        # REACTIVE STATE
        elif self.state == REACTIVE:

            if stuck:
                self.abort(
                    "STUCK", "APF made no progress"
                )

                self._draw(pose, scan)
                return self.state

            v, w = self.reactive.compute(
                pose, scan, self.goal
            )

        else:
            self.robot.stop()
            return self.state

        # Limit the robot's velocity
        v = float(np.clip(v, -0.22, 0.22))
        w = float(np.clip(w, -2.84, 2.84))

        # Send the velocity command
        self.robot.set_cmd_vel(v, w)

        # Record performance metrics
        if self.recorder:
            self.recorder.log(
                t, true_pose, self.robot.cmd, clearance
            )

        # Update visualization
        self._draw(pose, scan, carrot)

        return self.state

    # -------------------------------------------------------------------
    def _draw(self, pose, scan, carrot=None):
        self._step += 1
        if self.viz and self.p["draw_3d"] and self._step % 6 == 0:
            true = self.robot.get_true_pose()
            self.viz.add_trail_point(true[0], true[1])
        if self._step % 3 == 0:
            true = self.robot.get_true_pose()
            if not self.trail or dist(self.trail[-1], true) > 0.03:
                self.trail.append(true[:2])
        if self.overlay and self._step % self.p["overlay_every"] == 0:
            text = "%s | %s\n%s" % (getattr(self, "planner_name", "-"), self.state, self.status_text[:40])
            self.overlay.update(pose, self.goal, self.trail,
                                scan.points_world(pose) if scan is not None else None,
                                carrot, text)
