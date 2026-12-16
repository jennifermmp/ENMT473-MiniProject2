"""A* on the inflated costmap.  [STUDENT -- implement plan()]

Requirements
------------
* Search the costmap grid (self.costmap) from the start cell to the goal cell
  with an 8-connected neighbourhood.
* Never expand a lethal cell (costmap.lethal[iy, ix] is True). Do not let a
  diagonal move cut the corner of a lethal cell.
* Use an admissible heuristic (e.g. octile distance in metres).
* Edge cost: at least the step length. You may add a penalty from
  costmap.cost[iy, ix] (0..1, high near obstacles) so paths keep away from
  walls. Explain your choice in the report.
* Return a PlanResult (see planners/base.py):
    - PlanStatus.OK with a list of world (x, y) points from start to goal
    - PlanStatus.GOAL_OCCUPIED if the goal cell is lethal or outside the map
    - PlanStatus.START_OCCUPIED if no free cell is near the start
    - PlanStatus.NO_PATH when the open list empties (goal unreachable)
  and put diagnostics such as the number of expanded nodes in `info`.

Useful costmap API (mp2nav/occupancy_grid.py)
---------------------------------------------
    costmap.world_to_grid(x, y) -> (ix, iy)      costmap.grid_to_world(ix, iy) -> (x, y)
    costmap.in_bounds(ix, iy)                    costmap.lethal[iy, ix], costmap.cost[iy, ix]
    costmap.nearest_free_cell(ix, iy)            costmap.width, costmap.height, costmap.resolution

Hints: `heapq` gives you a priority queue; store (f, tie_breaker, cell).
Check a popped cell against a closed set -- the heap will hold stale entries.
"""

import heapq  # noqa: F401
import math  # noqa: F401

from .base import GlobalPlanner, PlanResult, PlanStatus


class AStarPlanner(GlobalPlanner):
    name = "astar"

    def __init__(self, costmap, cost_weight=3.0, simplify=True, **params):
        super().__init__(costmap, **params)
        self.cost_weight = cost_weight      # weight of the inflation-cost penalty
        self.simplify = simplify            # optionally drop collinear points from the result

    def plan(self, start, goal):
        """start, goal: (x, y) in metres. Returns a PlanResult."""
        
        cm = self.costmap
        start_cell = cm.world_to_grid(*start)
        goal_cell = cm.world_to_grid(*goal)

        def is_free(cell):
            ix, iy = cell
            return cm.in_bounds(ix, iy) and not cm.lethal[iy, ix]

        # Check whether the goal is valid
        if not is_free(goal_cell):
            return PlanResult(
                None, PlanStatus.GOAL_OCCUPIED, {"expanded": 0}
            )

        # Find a nearby free cell if the start is occupied
        if not is_free(start_cell):
            start_cell = cm.nearest_free_cell(*start_cell)

            if start_cell is None:
                return PlanResult(
                    None, PlanStatus.START_OCCUPIED, {"expanded": 0}
                )

        # Octile distance heuristic
        def heuristic(cell):
            dx = abs(cell[0] - goal_cell[0])
            dy = abs(cell[1] - goal_cell[1])

            return cm.resolution * (
                max(dx, dy) + (math.sqrt(2) - 1) * min(dx, dy)
            )

        # Eight possible movement directions
        neighbors = [
            (1, 0), (-1, 0), (0, 1), (0, -1),
            (1, 1), (1, -1), (-1, 1), (-1, -1)
        ]

        open_list = []
        closed = set()
        came_from = {}
        g_score = {start_cell: 0.0}

        counter = 0
        expanded = 0

        heapq.heappush(
            open_list, (heuristic(start_cell), counter, start_cell)
        )

        while open_list:
            _, _, current = heapq.heappop(open_list)

            if current in closed:
                continue

            closed.add(current)
            expanded += 1

            # Reconstruct the path when the goal is reached
            if current == goal_cell:
                cells = [current]

                while current in came_from:
                    current = came_from[current]
                    cells.append(current)

                cells.reverse()

                # Remove unnecessary collinear points
                if self.simplify and len(cells) > 2:
                    simplified = [cells[0]]

                    for i in range(1, len(cells) - 1):
                        a = cells[i - 1]
                        b = cells[i]
                        c = cells[i + 1]

                        d1 = (b[0] - a[0], b[1] - a[1])
                        d2 = (c[0] - b[0], c[1] - b[1])

                        if d1 != d2:
                            simplified.append(b)

                    simplified.append(cells[-1])
                    cells = simplified

                path = [
                    cm.grid_to_world(ix, iy)
                    for ix, iy in cells
                ]

                if start_cell == cm.world_to_grid(*start):
                    path[0] = tuple(start)

                if len(path) == 1:
                    path.append(tuple(goal))
                else:
                    path[-1] = tuple(goal)

                return PlanResult(
                    path, PlanStatus.OK, {"expanded": expanded}
                )

            cx, cy = current

            for dx, dy in neighbors:
                neighbor = (cx + dx, cy + dy)

                if not is_free(neighbor) or neighbor in closed:
                    continue

                # Prevent diagonal corner cutting
                if dx != 0 and dy != 0:
                    if not is_free((cx + dx, cy)):
                        continue

                    if not is_free((cx, cy + dy)):
                        continue

                nx, ny = neighbor

                step = math.hypot(dx, dy) * cm.resolution

                # Penalize paths close to obstacles
                edge_cost = step * (
                    1.0 + self.cost_weight * cm.cost[ny, nx]
                )

                tentative_g = g_score[current] + edge_cost

                if tentative_g < g_score.get(neighbor, math.inf):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g

                    f_score = tentative_g + heuristic(neighbor)

                    counter += 1

                    heapq.heappush(
                        open_list, (f_score, counter, neighbor)
                    )

        # No collision free path exists on the grid
        return PlanResult(
            None, PlanStatus.NO_PATH, {"expanded": expanded}
        )
    