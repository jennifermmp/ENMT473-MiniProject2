#!/usr/bin/env python3
"""Quick 2-D kinematic simulator for debugging -- runs WITHOUT Webots.

It fakes the TurtleBot interface (unicycle kinematics + a ray-cast lidar on the
occupancy-grid map) and runs your Navigator, planners and followers unchanged,
then saves a plot. Use it to debug logic quickly; the Webots simulation is still
the real test (wheel slip, real lidar noise, contacts, timing) and is what your
video and results must come from.

    python3 tools/sim2d.py --world static_obstacles --trial u_trap --planner astar
    python3 tools/sim2d.py --world corridor_clutter --planner apf --all
    python3 tools/sim2d.py --world open_arena --planner rrt --follower pid --seed 3
"""

import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CTRL = os.path.join(ROOT, "controllers", "mp2_navigator")
sys.path.insert(0, CTRL)

import config  # noqa: E402
from mp2nav.local_control.apf_follower import APFFollower  # noqa: E402
from mp2nav.local_control.pid_follower import PIDFollower  # noqa: E402
from mp2nav.local_control.pure_pursuit import PurePursuit  # noqa: E402
from mp2nav.navigator import Navigator  # noqa: E402
from mp2nav.occupancy_grid import Costmap, OccupancyGrid  # noqa: E402
from mp2nav.planners.astar import AStarPlanner  # noqa: E402
from mp2nav.planners.rrt import RRTPlanner, RRTStarPlanner  # noqa: E402
from mp2nav.reactive.apf import APFPlanner  # noqa: E402
from mp2nav.robot_interface import LaserScan, TurtleBot  # noqa: E402


class FakeTurtleBot:
    """Implements the subset of TurtleBot used by the navigation stack."""

    dt = 0.032
    RADIUS = TurtleBot.RADIUS
    LIDAR_OFFSET = TurtleBot.LIDAR_OFFSET

    def __init__(self, costmap, pose, n_beams=360, range_noise=0.0043, seed=0):
        self.cm = costmap
        self.pose = list(pose)
        self.time = 0.0
        self.cmd = (0.0, 0.0)
        self.angles = -math.pi + np.arange(n_beams) * 2 * math.pi / n_beams
        self.range_noise = range_noise
        self.rng = np.random.default_rng(seed)
        self.occ = costmap.grid.data != 0

    def step(self):
        v, w = self.cmd
        x, y, th = self.pose
        self.pose = [x + v * math.cos(th) * self.dt, y + v * math.sin(th) * self.dt, th + w * self.dt]
        self.time += self.dt
        return True

    def get_true_pose(self):
        return tuple(self.pose)

    get_pose = get_true_pose

    def get_scan(self, rmax=3.5, rmin=0.12, step=0.02):
        x, y, th = self.pose
        lx = x + self.LIDAR_OFFSET[0] * math.cos(th)
        ly = y + self.LIDAR_OFFSET[0] * math.sin(th)
        r = np.arange(rmin, rmax, step)
        a = self.angles + th
        X = lx + np.outer(np.cos(a), r)
        Y = ly + np.outer(np.sin(a), r)
        ox, oy = self.cm.grid.origin
        res = self.cm.resolution
        ix = np.clip(((X - ox) / res).astype(int), 0, self.cm.width - 1)
        iy = np.clip(((Y - oy) / res).astype(int), 0, self.cm.height - 1)
        hit = self.occ[iy, ix]
        first = np.where(hit.any(axis=1), hit.argmax(axis=1), -1)
        ranges = np.where(first >= 0, r[np.maximum(first, 0)], np.inf)
        ranges = ranges + self.rng.normal(0, self.range_noise, ranges.shape)
        return LaserScan(ranges, self.angles.copy(), rmin, rmax, self.LIDAR_OFFSET)

    def set_cmd_vel(self, v, w):
        v = max(-TurtleBot.V_MAX, min(TurtleBot.V_MAX, v))
        w = max(-TurtleBot.W_MAX, min(TurtleBot.W_MAX, w))
        wl = (v - 0.5 * TurtleBot.WHEEL_BASE * w) / TurtleBot.WHEEL_RADIUS
        wr = (v + 0.5 * TurtleBot.WHEEL_BASE * w) / TurtleBot.WHEEL_RADIUS
        k = max(abs(wl), abs(wr)) / TurtleBot.MAX_WHEEL_SPEED
        if k > 1:
            wl, wr = wl / k, wr / k
        self.cmd = ((wl + wr) * 0.5 * TurtleBot.WHEEL_RADIUS,
                    (wr - wl) * TurtleBot.WHEEL_RADIUS / TurtleBot.WHEEL_BASE)

    def stop(self):
        self.cmd = (0.0, 0.0)

    def in_collision(self):
        return self.cm.clearance(self.pose[0], self.pose[1]) < self.RADIUS


def build(costmap, seed):
    planners = {
        "astar": AStarPlanner(costmap, **config.PLANNERS["astar"]),
        "rrt": RRTPlanner(costmap, seed=seed, **config.PLANNERS["rrt"]),
        "rrtstar": RRTStarPlanner(costmap, seed=seed, **config.PLANNERS["rrtstar"]),
    }
    followers = {
        "pure_pursuit": PurePursuit(**config.FOLLOWERS["pure_pursuit"]),
        "pid": PIDFollower(**config.FOLLOWERS["pid"]),
        "apf": APFFollower(**config.FOLLOWERS["apf"]),
    }
    return planners, followers, APFPlanner(**config.APF)


def run_trial(costmap, trial, planner, follower, seed=1, verbose=True):
    robot = FakeTurtleBot(costmap, trial["start"], seed=seed)
    planners, followers, apf = build(costmap, seed)
    params = dict(config.NAVIGATOR, draw_3d=False, draw_tree=False)
    nav = Navigator(robot, costmap, planners, followers, apf, params)
    if not verbose:
        nav._say = lambda msg: setattr(nav, "status_text", msg)
    nav.set_goal(trial["goal"], planner, follower)
    traj = [robot.get_true_pose()]
    while not nav.done and robot.time < nav.timeout + 5:
        nav.tick()
        robot.step()
        traj.append(robot.get_true_pose())
    status = nav.result["status"] if nav.result else "TIMEOUT"
    return status, np.array(traj), getattr(nav, "path", None), robot.time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="static_obstacles")
    ap.add_argument("--trial", default=None)
    ap.add_argument("--all", action="store_true", help="run every trial of the world")
    ap.add_argument("--planner", default="astar")
    ap.add_argument("--follower", default="pure_pursuit")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=None, help="plot file (default logs/sim2d_<world>_<planner>.png)")
    args = ap.parse_args()

    grid = OccupancyGrid.from_yaml(os.path.join(ROOT, "maps", args.world + ".yaml"))
    cm = Costmap(grid, **config.COSTMAP)
    with open(os.path.join(ROOT, "config", "trials.json")) as f:
        trials = json.load(f)[args.world]
    if args.trial:
        trials = [t for t in trials if t["name"] == args.trial]
    elif not args.all:
        trials = trials[:1]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(trials), figsize=(4.5 * len(trials), 4.5), squeeze=False)
    for ax, tr in zip(axes[0], trials):
        status, traj, path, t = run_trial(cm, tr, args.planner, args.follower, args.seed)
        print("%-22s %-8s %-12s %-11s t=%.1fs" % (tr["name"], args.planner, args.follower, status, t))
        xmin, xmax, ymin, ymax = cm.bounds
        ax.imshow(np.where(grid.data != 0, 0.0, np.where(cm.lethal, 0.75, 1.0)), origin="lower",
                  extent=[xmin, xmax, ymin, ymax], cmap="gray", vmin=0, vmax=1)
        if path is not None:
            p = np.asarray(path)
            ax.plot(p[:, 0], p[:, 1], "b-", lw=1, label="plan")
        ax.plot(traj[:, 0], traj[:, 1], "r-", lw=1.5, label="robot")
        ax.plot(*tr["goal"], "g*", ms=12)
        ax.set_title("%s: %s" % (tr["name"], status), fontsize=9)
        ax.set_aspect("equal")
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    out = args.out or os.path.join(ROOT, "logs", "sim2d_%s_%s.png" % (args.world, args.planner))
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print("plot:", out)


if __name__ == "__main__":
    main()
