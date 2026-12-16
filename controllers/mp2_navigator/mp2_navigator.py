"""ENMT473 Mini-project 2 -- Webots controller entry point.  [PROVIDED]

Runs on the TurtleBot3 Burger (as a supervisor) in any of the mp2 worlds.

Interactive mode (default)
    The robot drives to the red GOAL marker. Drag the marker (Shift + drag, or
    use its translation handles) to send a new goal. Click the 3-D view first so
    it has keyboard focus, then:
        1 A*   2 RRT   3 RRT*   4 APF (reactive only)     -> replan to current goal
        P pure pursuit   I PID   H hybrid APF follower    -> choose local controller
        G go / replan    S stop    R reset robot to the world's start pose

Batch mode
    Runs every trial in config/trials.json for this world with every planner,
    writes logs/<world>_results.csv and logs/traj/*.csv, then quits Webots.

Arguments (robot controllerArgs, one per line) or environment variables:
    --mode=interactive|batch        MP2_MODE
    --planner=astar                 MP2_PLANNER          (interactive start-up planner)
    --follower=pure_pursuit         MP2_FOLLOWER
    --planners=astar,rrt,rrtstar,apf  MP2_PLANNERS       (batch)
    --repeats=3                     MP2_REPEATS          (batch, randomised planners)
    --trials=name1,name2            MP2_TRIALS           (batch subset)
    --pose-noise=0.02,0.01          MP2_POSE_NOISE       (sigma_xy m, sigma_theta rad)
    --fast                          MP2_FAST=1           (batch: skip drawing, fast mode)
"""

import json
import os
import sys

from controller import Supervisor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

import config  # noqa: E402
from mp2nav.local_control.apf_follower import APFFollower  # noqa: E402
from mp2nav.local_control.pid_follower import PIDFollower  # noqa: E402
from mp2nav.local_control.pure_pursuit import PurePursuit  # noqa: E402
from mp2nav.metrics import TrialRecorder  # noqa: E402
from mp2nav.navigator import Navigator  # noqa: E402
from mp2nav.occupancy_grid import Costmap, OccupancyGrid  # noqa: E402
from mp2nav.planners.astar import AStarPlanner  # noqa: E402
from mp2nav.planners.rrt import RRTPlanner, RRTStarPlanner  # noqa: E402
from mp2nav.reactive.apf import APFPlanner  # noqa: E402
from mp2nav.robot_interface import TurtleBot  # noqa: E402
from mp2nav.visualization import MapOverlay, SceneViz  # noqa: E402

KEY_PLANNERS = {"1": "astar", "2": "rrt", "3": "rrtstar", "4": "apf"}
KEY_FOLLOWERS = {"P": "pure_pursuit", "I": "pid", "H": "apf"}


def parse_options(argv):
    opts = {}
    for a in argv:
        if a.startswith("--"):
            k, _, v = a[2:].partition("=")
            opts[k.replace("-", "_")] = v if v else "1"
    for k in ("mode", "planner", "follower", "planners", "repeats", "trials", "pose_noise", "fast"):
        env = os.environ.get("MP2_" + k.upper())
        if env:
            opts[k] = env
    return opts


def build_stack(sv, opts, world):
    noise = tuple(float(x) for x in opts["pose_noise"].split(",")) if "pose_noise" in opts else config.ROBOT["pose_noise"]
    robot = TurtleBot(sv, pose_noise=noise)
    grid = OccupancyGrid.from_yaml(os.path.join(ROOT, "maps", world + ".yaml"))
    costmap = Costmap(grid, **config.COSTMAP)
    planners = {
        "astar": AStarPlanner(costmap, **config.PLANNERS["astar"]),
        "rrt": RRTPlanner(costmap, **config.PLANNERS["rrt"]),
        "rrtstar": RRTStarPlanner(costmap, **config.PLANNERS["rrtstar"]),
    }
    followers = {
        "pure_pursuit": PurePursuit(**config.FOLLOWERS["pure_pursuit"]),
        "pid": PIDFollower(**config.FOLLOWERS["pid"]),
        "apf": APFFollower(**config.FOLLOWERS["apf"]),
    }
    reactive = APFPlanner(**config.APF)
    nav_params = dict(config.NAVIGATOR)
    fast = opts.get("fast") == "1"
    if fast:
        nav_params.update(draw_3d=False, draw_tree=False)
    viz = SceneViz(sv)
    display = sv.getDevice("map_display")
    overlay = None if fast else MapOverlay(display, costmap)
    recorder = TrialRecorder(os.path.join(ROOT, "logs"), world)
    nav = Navigator(robot, costmap, planners, followers, reactive, nav_params,
                    recorder=recorder, viz=viz, overlay=overlay)
    return robot, costmap, planners, nav


# ---------------------------------------------------------------------------
def run_interactive(sv, robot, nav, opts):
    planner = opts.get("planner", "astar")
    follower = opts.get("follower", "pure_pursuit")
    start_pose = robot.get_true_pose()
    print(__doc__.split("Batch mode")[0], flush=True)
    for _ in range(10):                       # let sensors warm up
        robot.step()
    last_marker = robot.get_goal_marker()
    nav.set_goal(last_marker, planner, follower)
    pending, t_moved = None, 0.0
    while robot.step():
        key = robot.get_key()
        while key is not None:
            goal = robot.get_goal_marker()
            if key in KEY_PLANNERS:
                planner = KEY_PLANNERS[key]
                nav.set_goal(goal, planner, follower)
            elif key in KEY_FOLLOWERS:
                follower = KEY_FOLLOWERS[key]
                print("follower ->", follower, "(press G or a planner key to apply)", flush=True)
            elif key == "G":
                nav.set_goal(goal, planner, follower)
            elif key == "S":
                if not nav.done:
                    nav.abort("CANCELLED", "stopped by user")
            elif key == "R":
                if not nav.done:
                    nav.abort("CANCELLED", "reset")
                robot.reset_pose(*start_pose)
            key = robot.get_key()
        # goal marker dragged? wait until it has been still for 0.5 s
        m = robot.get_goal_marker()
        if m is not None and (abs(m[0] - last_marker[0]) > 0.02 or abs(m[1] - last_marker[1]) > 0.02):
            last_marker, pending, t_moved = m, m, robot.time
        if pending is not None and robot.time - t_moved > 0.5:
            nav.set_goal(pending, planner, follower)
            pending = None
        nav.tick()


def run_batch(sv, robot, planners, nav, opts, world):
    with open(os.path.join(ROOT, "config", "trials.json")) as f:
        trials = json.load(f).get(world, [])
    if "trials" in opts:
        keep = set(opts["trials"].split(","))
        trials = [t for t in trials if t["name"] in keep]
    plist = opts["planners"].split(",") if "planners" in opts else config.BATCH["planners"]
    follower = opts.get("follower", config.BATCH["follower"])
    repeats = int(opts.get("repeats", config.BATCH["repeats"]))
    if opts.get("fast") == "1":
        sv.simulationSetMode(Supervisor.SIMULATION_MODE_FAST)
    results = []
    for tr in trials:
        for planner in plist:
            reps = repeats if planner in ("rrt", "rrtstar") else 1
            for r in range(reps):
                seed = config.BATCH["base_seed"] + r
                if planner in planners and hasattr(planners[planner], "reseed"):
                    planners[planner].reseed(seed)
                robot.reset_pose(*tr["start"])
                robot.set_goal_marker(*tr["goal"])
                for _ in range(8):            # let physics settle after teleport
                    robot.step()
                nav.set_goal(tr["goal"], planner, follower,
                             trial_meta=dict(trial=tr["name"], expect=tr["expect"], repeat=r, seed=seed))
                hard_limit = robot.time + nav.timeout + 30.0
                while not nav.done:
                    if not robot.step():
                        return
                    nav.tick()
                    if robot.time > hard_limit:
                        nav.abort("TIMEOUT", "batch hard limit")
                res = nav.result or {}
                results.append(res)
                print("RESULT %-18s %-22s %-8s r%d -> %-11s t=%s L=%s" % (
                    world, tr["name"], planner, r, res.get("status"),
                    res.get("time_to_goal_s"), res.get("executed_length_m")), flush=True)
    ok = sum(int(r.get("success", 0)) for r in results)
    print("BATCH DONE %s: %d/%d trials correct" % (world, ok, len(results)), flush=True)
    for _ in range(5):
        robot.step()
    sv.simulationQuit(0)


def main():
    sv = Supervisor()
    opts = parse_options(sys.argv[1:])
    world = os.path.splitext(os.path.basename(sv.getWorldPath()))[0]
    robot, costmap, planners, nav = build_stack(sv, opts, world)
    if opts.get("mode", "interactive") == "batch":
        run_batch(sv, robot, planners, nav, opts, world)
    else:
        run_interactive(sv, robot, nav, opts)


if __name__ == "__main__":
    main()
