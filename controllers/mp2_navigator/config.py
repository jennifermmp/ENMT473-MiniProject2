"""All tunable parameters in one place.

The planner / controller values are reasonable starting points, not tuned
answers: expect to change them and justify your choices in the report.

Values here are defaults; most can be overridden from the robot's
`controllerArgs` in the world file (see mp2_navigator.py --help) or from
environment variables MP2_<NAME> (used by tools/run_batch.py).
"""

import math

COSTMAP = dict(
    inscribed_radius=0.12,     # m; TurtleBot3 Burger circumscribed radius ~0.105 + margin
    inflation_radius=0.40,     # m; cost decays to zero here
    cost_scaling=10.0,         # 1/m; exp(-k (d - inscribed))
)

PLANNERS = dict(
    astar=dict(cost_weight=3.0, simplify=True),
    rrt=dict(step=0.30, goal_bias=0.10, max_iter=6000, clearance=0.18, shortcut=False),
    rrtstar=dict(step=0.30, goal_bias=0.10, max_iter=5000, clearance=0.18, shortcut=False,
                 rewire_radius_max=1.0),
)

APF = dict(zeta=1.0, d_star=1.0, eta=0.002, q_star=0.50, robot_radius=0.105,
           v_max=0.18, w_max=1.8)      # starting values -- tune and extend

FOLLOWERS = dict(
    pure_pursuit=dict(v_desired=0.18, lookahead_time=1.6, lookahead_min=0.25,
                      lookahead_max=0.50, min_turn_radius=0.45, v_min=0.05,
                      approach_dist=0.5, rotate_threshold=math.radians(40),
                      w_rotate=1.2, w_max=1.8),
    pid=dict(v_desired=0.18, lookahead=0.35, kp=2.2, ki=0.05, kd=0.15, w_max=1.8),
    apf=dict(lookahead=0.6),          # bonus hybrid follower
)

NAVIGATOR = dict(
    goal_tolerance=0.10,       # m
    max_deviation=0.35,        # m off the path before replanning
    max_replans=3,
    stuck_time_s=15.0,         # s without progress -> recovery / STUCK
    progress_epsilon=0.05,     # m of progress that resets the stuck timer
    timeout_base_s=40.0,       # mission budget = base + per_m * straight-line distance
    timeout_per_m_s=8.0,
    abort_on_collision=True,
    draw_3d=True,
    draw_tree=True,
    overlay_every=4,           # update the map overlay every N control steps
)

ROBOT = dict(
    pose_noise=(0.0, 0.0),     # (sigma_xy [m], sigma_theta [rad]) added to get_pose()
)

BATCH = dict(
    planners=["astar", "rrt", "rrtstar", "apf"],
    follower="pure_pursuit",
    repeats=3,                 # repeats for randomised planners (rrt, rrtstar)
    base_seed=1,
)
