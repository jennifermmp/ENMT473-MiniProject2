# Mini-project 2 -- planner comparison

## open_arena

| Planner | Follower | n | Success | Time [s] | Length [m] | Length / straight | Mean abs curvature [1/m] | Std omega [rad/s] | Planning [ms] | Outcomes |
|---|---|---|---|---|---|---|---|---|---|---|
| A* | pure_pursuit | 3 | 100% | 20.12 | 3.11 | 0.95 | 0.49 | 0.13 | 1 | SUCCEEDED:3 |
| RRT | pure_pursuit | 9 | 100% | 25.51 | 3.65 | 1.09 | 1.60 | 0.29 | 1 | SUCCEEDED:9 |
| RRT* | pure_pursuit | 9 | 100% | 20.11 | 3.11 | 0.95 | 0.50 | 0.14 | 2239 | SUCCEEDED:9 |
| APF | - | 3 | 100% | 17.72 | 3.11 | 0.95 | 0.58 | 0.24 | 0 | SUCCEEDED:3 |

## static_obstacles

| Planner | Follower | n | Success | Time [s] | Length [m] | Length / straight | Mean abs curvature [1/m] | Std omega [rad/s] | Planning [ms] | Outcomes |
|---|---|---|---|---|---|---|---|---|---|---|
| A* | pure_pursuit | 3 | 100% | 33.26 | 5.56 | 1.11 | 0.63 | 0.15 | 15 | SUCCEEDED:3 |
| RRT | pure_pursuit | 9 | 100% | 41.35 | 6.53 | 1.31 | 1.28 | 0.25 | 5 | SUCCEEDED:9 |
| RRT* | pure_pursuit | 9 | 100% | 30.76 | 5.15 | 1.03 | 0.35 | 0.09 | 1868 | SUCCEEDED:9 |
| APF | - | 3 | 67% | 31.52 | 5.46 | 1.07 | 1.01 | 0.43 | 0 | SUCCEEDED:2 TIMEOUT:1 |

## corridor_clutter

| Planner | Follower | n | Success | Time [s] | Length [m] | Length / straight | Mean abs curvature [1/m] | Std omega [rad/s] | Planning [ms] | Outcomes |
|---|---|---|---|---|---|---|---|---|---|---|
| A* | pure_pursuit | 3 | 100% | 37.51 | 6.23 | 1.12 | 0.63 | 0.17 | 20 | SUCCEEDED:3 |
| RRT | pure_pursuit | 9 | 100% | 45.91 | 7.07 | 1.25 | 1.28 | 0.26 | 118 | SUCCEEDED:9 |
| RRT* | pure_pursuit | 9 | 100% | 37.43 | 6.22 | 1.11 | 0.52 | 0.15 | 1257 | SUCCEEDED:9 |
| APF | - | 3 | 33% | 40.42 | 6.33 | 1.14 | 3.22 | 0.79 | 0 | STUCK:1 SUCCEEDED:1 TIMEOUT:1 |

## unreachable_goal

| Planner | Follower | n | Success | Time [s] | Length [m] | Length / straight | Mean abs curvature [1/m] | Std omega [rad/s] | Planning [ms] | Outcomes |
|---|---|---|---|---|---|---|---|---|---|---|
| A* | pure_pursuit | 3 | 100% | 32.38 | 5.41 | 1.08 | 0.79 | 0.18 | 28 | SUCCEEDED:1 UNREACHABLE:2 |
| RRT | pure_pursuit | 9 | 100% | 41.99 | 6.31 | 1.26 | 1.48 | 0.26 | 622 | SUCCEEDED:3 UNREACHABLE:6 |
| RRT* | pure_pursuit | 9 | 100% | 30.61 | 5.13 | 1.03 | 0.32 | 0.10 | 1093 | SUCCEEDED:3 UNREACHABLE:6 |
| APF | - | 3 | 67% | 29.70 | 5.29 | 1.06 | 0.56 | 0.21 | 0 | SUCCEEDED:1 TIMEOUT:1 UNREACHABLE:1 |
