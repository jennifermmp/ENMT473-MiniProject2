"""Single source of truth for the Mini-project 2 test worlds.

Every world below is used three ways by ``make_worlds.py``:
  1. written out as a Webots world (worlds/<name>.wbt),
  2. rasterised into an occupancy-grid map (maps/<name>.pgm + .yaml) -- the
     pre-built map the robot is given,
  3. its start/goal trials are written to config/trials.json for batch runs.

Units are metres and radians. The arena floor spans
[-sx/2, sx/2] x [-sy/2, sy/2]; Webots' RectangleArena walls sit just outside it.

Obstacle types
  box : {"type": "box", "c": (x, y), "size": (sx, sy), "yaw": 0.0}
  cyl : {"type": "cyl", "c": (x, y), "r": radius}
"""

import math
import random

OBSTACLE_HEIGHT = 0.30


def wall(x0, y0, x1, y1, t=0.10):
    """Axis-aligned wall from (x0, y0) to (x1, y1) with thickness t."""
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    sx = abs(x1 - x0) if abs(x1 - x0) > 1e-9 else t
    sy = abs(y1 - y0) if abs(y1 - y0) > 1e-9 else t
    if abs(x1 - x0) > 1e-9 and abs(y1 - y0) > 1e-9:
        raise ValueError("wall() is for axis-aligned walls only")
    return {"type": "box", "c": (cx, cy), "size": (sx, sy), "yaw": 0.0}


def box(cx, cy, sx, sy, yaw=0.0):
    return {"type": "box", "c": (cx, cy), "size": (sx, sy), "yaw": yaw}


def cyl(cx, cy, r):
    return {"type": "cyl", "c": (cx, cy), "r": r}


def trial(name, start, goal, expect="reach"):
    """start = (x, y, yaw_deg), goal = (x, y). expect: 'reach' or 'unreachable'."""
    return {"name": name, "start": [start[0], start[1], math.radians(start[2])],
            "goal": [goal[0], goal[1]], "expect": expect}


# --------------------------------------------------------------------------
# World 1: open arena -- straight-line point-to-point navigation
# --------------------------------------------------------------------------
OPEN_ARENA = {
    "name": "open_arena",
    "title": "Open arena (straight-line point-to-point)",
    "size": (5.0, 5.0),
    "obstacles": [],
    "trials": [
        trial("diagonal", (-1.8, -1.8, 45), (1.8, 1.8)),
        trial("straight_x", (-1.9, 0.0, 0), (1.9, 0.0)),
        trial("turn_around", (0.0, -1.5, 90), (0.5, -2.0)),
    ],
}

# --------------------------------------------------------------------------
# World 2: static obstacles, including a concave U-trap facing the start
# --------------------------------------------------------------------------
STATIC_OBSTACLES = {
    "name": "static_obstacles",
    "title": "Static obstacles with a concave U-trap",
    "size": (6.0, 6.0),
    "obstacles": [
        # U-trap, opening toward -x, centred on the y = 0 line
        wall(0.70, -0.70, 0.70, 0.70),          # back of the U
        wall(-0.10, 0.70, 0.75, 0.70),          # upper arm
        wall(-0.10, -0.70, 0.75, -0.70),        # lower arm
        # scattered boxes and pillars
        box(-1.6, 1.6, 0.6, 0.6),
        box(1.7, -1.8, 0.8, 0.4, math.radians(30)),
        box(-1.2, -1.9, 0.5, 0.9),
        box(2.0, 1.4, 0.5, 0.5, math.radians(45)),
        cyl(-0.6, 2.1, 0.25),
        cyl(0.4, -2.2, 0.20),
        cyl(1.6, 0.0, 0.18),
        cyl(-2.0, -1.0, 0.20),
    ],
    "trials": [
        trial("u_trap", (-2.4, 0.0, 0), (2.4, 0.0)),
        trial("south_route", (-2.4, -2.4, 0), (2.5, -0.9)),
        trial("north_route", (-2.4, 2.4, -20), (2.4, 0.8)),
    ],
}

# --------------------------------------------------------------------------
# World 3: narrow corridor (left) + cluttered pillar field (right)
# --------------------------------------------------------------------------
def _clutter_field(seed=7):
    rng = random.Random(seed)
    pillars = []
    xs = [0.25 + 0.68 * i for i in range(5)]       # 0.25 .. 2.97
    ys = [-1.95 + 0.66 * j for j in range(7)]      # -1.95 .. 2.01
    for x in xs:
        for y in ys:
            if rng.random() < 0.30:                # thin the grid out a little
                continue
            jx, jy = rng.uniform(-0.06, 0.06), rng.uniform(-0.06, 0.06)
            pillars.append(cyl(x + jx, y + jy, rng.uniform(0.08, 0.11)))
    return pillars


CORRIDOR_CLUTTER = {
    "name": "corridor_clutter",
    "title": "Narrow corridor and cluttered pillar field",
    "size": (7.0, 5.0),
    "obstacles": [
        # Thick partition between the two left rooms, pierced by a 0.55 m channel
        box(-2.90, 0.0, 1.20, 0.80),             # x in [-3.5, -2.3]
        box(-1.125, 0.0, 1.25, 0.80),            # x in [-1.75, -0.5]
        # Vertical divider between corridor zone and clutter zone, with a
        # 0.60 m doorway at y in [-1.6, -1.0]
        wall(-0.45, -2.5, -0.45, -1.6),
        wall(-0.45, -1.0, -0.45, 2.5),
    ] + _clutter_field(),
    "trials": [
        trial("channel", (-2.9, -1.8, 90), (-2.9, 1.8)),
        trial("clutter", (-0.05, -2.2, 45), (3.25, 2.25)),
        trial("channel_door_clutter", (-3.0, 2.0, -90), (3.25, -2.25)),
    ],
}

# --------------------------------------------------------------------------
# World 4: unreachable goals (sealed enclosure, goal inside an obstacle)
# --------------------------------------------------------------------------
UNREACHABLE_GOAL = {
    "name": "unreachable_goal",
    "title": "Unreachable-goal handling",
    "size": (5.0, 5.0),
    "obstacles": [
        # Sealed 1.2 m x 1.2 m enclosure centred at (1.2, 1.2)
        wall(0.55, 0.55, 1.85, 0.55),
        wall(0.55, 1.85, 1.85, 1.85),
        wall(0.60, 0.55, 0.60, 1.85),
        wall(1.80, 0.55, 1.80, 1.85),
        # Solid block whose centre is used as a "goal inside an obstacle"
        box(-1.0, 1.2, 0.8, 0.8),
        box(0.8, -1.2, 0.5, 1.2),
    ],
    "trials": [
        trial("inside_enclosure", (-1.8, -1.8, 45), (1.2, 1.2), expect="unreachable"),
        trial("inside_obstacle", (-1.8, -1.8, 45), (-1.0, 1.2), expect="unreachable"),
        trial("beside_enclosure", (-1.8, -1.8, 45), (2.2, 1.2)),
    ],
}

WORLDS = [OPEN_ARENA, STATIC_OBSTACLES, CORRIDOR_CLUTTER, UNREACHABLE_GOAL]
