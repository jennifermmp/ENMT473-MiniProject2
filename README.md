# ENMT473 Mini-project 2 — Path Planning and Control of TurtleBot 3 (Webots)

A layered navigation stack (navigator, global planner, path follower, reactive
planner) for the TurtleBot3 Burger, written from scratch in Python and run in Webots. See the project handout for the full requirements.

## Requirements

* Webots R2025a (the worlds pull the TurtleBot3 model from the Webots GitHub
  release the first time they open, so the first launch needs internet access)
* Python 3.8+ with `numpy`; `matplotlib` for the tools in `tools/`
* Nothing else to install (no SciPy needed)

If Webots cannot find your Python, set it under *Tools → Preferences → Python command*.

## Layout

```
mp2_webots/
├── worlds/                     four test worlds (generated — edit tools/scenarios.py instead)
├── maps/                       occupancy grids for each world (.pgm + .yaml)       
├── config/trials.json          start/goal pairs per world for batch runs
├── controllers/mp2_navigator/
│   ├── mp2_navigator.py        entry point: interactive and batch modes        [provided]
│   ├── config.py               every tunable parameter                          [tune]
│   └── mp2nav/
│       ├── robot_interface.py  pose, laser scan, cmd_vel, goal marker          [provided]
│       ├── occupancy_grid.py   map loading, costmap, collision checks          [provided]
│       ├── visualization.py    3-D drawing + 2-D map overlay                   [provided]
│       ├── geometry.py         small helpers                                    [provided]
│       ├── navigator.py        supervisory state machine                        [Implemented: tick()]
│       ├── metrics.py          trial recorder [provided] + metric functions     [Implemented]
│       ├── planners/
│       │   ├── base.py         GlobalPlanner / PlanResult interface             [provided]
│       │   ├── astar.py        A*                                               [Implemented]
│       │   └── rrt.py          RRT and RRT*                                     [Implemented]
│       ├── reactive/apf.py     artificial potential field                       [Implemented]
│       └── local_control/
│           ├── base.py         PathFollower interface                           [provided]
│           ├── pure_pursuit.py pure pursuit                                     [Implemented]
│           ├── pid_follower.py PID steering                                     [bonus]
│           └── apf_follower.py APF toward a carrot on the global path           [bonus]
└── tools/
    ├── run_batch.py            headless batch evaluation
    ├── summarize.py            tables + figures from logs/
    ├── sim2d.py                2-D kinematic simulator for quick debugging (no Webots)
    ├── make_worlds.py          regenerate worlds/maps/trials from scenarios.py
    └── scenarios.py            world geometry and trials
```

## Running

**Interactive.** Open any world in `worlds/` and press play. The robot plans to the red
goal marker with the planner set in the robot's `controllerArgs` (scene tree →
`DEF ROBOT TurtleBot3Burger` → `controllerArgs`). Drag the marker to send a new goal.
With the 3-D view focused:

| Key | Action |
|---|---|
| `1` `2` `3` `4` | A* / RRT / RRT* / APF (replans to the current goal) |
| `P` `I` `H` | pure pursuit / PID / hybrid APF follower (applies on next plan) |
| `G` | go / replan |
| `S` | stop |
| `R` | reset the robot to the world's start pose |

The map overlay in the corner shows the costmap (pink = lethal, blue = inflation), the
plan, the laser points, the trail and the goal. Double-click it to enlarge it.

**Batch.** Runs every trial in `config/trials.json` with every planner and writes
`logs/<world>_results.csv` plus one trajectory CSV per trial:

```bash
python3 tools/run_batch.py                                   # all worlds, all planners
python3 tools/run_batch.py --worlds static_obstacles --planners astar,apf
python3 tools/run_batch.py --planners astar,rrt --follower pid
python3 tools/summarize.py                                   # -> logs/summary.md, *.png
```

From the GUI you can do the same by setting `controllerArgs` to `--mode=batch`
(add `--planners=...`, `--repeats=...`, `--trials=...` as needed).
Results are appended, so delete `logs/` before a clean run.

**Quick debugging without Webots.**

```bash
python3 tools/sim2d.py --world corridor_clutter --planner rrt --all
```

This runs your navigator, planners and followers on a simple unicycle model with a
ray-cast lidar and saves a plot. It ignores wheel slip, contact dynamics and real lidar
noise, so use it for debugging only. Your results and video must come from Webots.

## Conventions

* World frame: x forward / y left / z up (ENU), metres and radians.
* `get_pose()` returns `(x, y, theta)` of the point midway between the wheels.
* `LaserScan.angles` increase counter-clockwise in the lidar frame (0 = forward);
  `points_world(pose)` gives the returns in the world frame.
* TurtleBot3 Burger limits: 0.22 m/s, 2.84 rad/s. Footprint radius ≈ 0.105 m.
* Costmap: `lethal[iy, ix]` (row = y), `cost` in [0, 1], `distance` in metres.

## Outcome codes

Every mission ends with one of `SUCCEEDED`, `UNREACHABLE`, `STUCK`, `TIMEOUT`,
`COLLISION` (see `navigator.py`). A trial counts as correct when a reachable goal
ends in `SUCCEEDED`, or an unreachable goal ends in `UNREACHABLE`.

## Team Members

- Jennifer Moreno
- Ramses Rojas

## Completed Implementation

The following six Python files were implemented:

- planners/astar.py - A* global path planning
- planners/rrt.py - RRT and RRT* global path planning
- reactive/apf.py - Artificial Potential Field
- local_control/pure_pursuit.py - Path-following controller
- navigator.py - Supervisory navigation
- metrics.py - Performance measurements

## Python Setup

Install the required libraries:

    python3 -m pip install numpy matplotlib

## Experimental Results

A total of 96 experimental trials were conducted in Webots.

| Planner | Correct Trials | Total Trials | Correct Outcome Rate |
|---|---:|---:|---:|
| A* | 12 | 12 | 100% |
| RRT | 36 | 36 | 100% |
| RRT* | 36 | 36 | 100% |
| APF | 8 | 12 | 66.67% |
| Overall | 92 | 96 | 95.83% |

RRT* produced shorter and smoother paths than standard RRT.
A* provided a good balance between planning time and path quality.
APF performed well in open environments but struggled with
complex obstacles and narrow passages.

The experimental results and figures are available in logs/.

## Team Contributions

Our team consisted of Jennifer and Ramses. We divided the six
implementation files equally, with each member responsible for
three files. We helped each other with coding, debugging,
system integration, simulation testing, analyzing the results,
and completing the final report.
