"""RRT and RRT* in continuous (x, y) space.  [STUDENT -- implement plan()]

Requirements
------------
RRT  : grow a tree from the start by repeatedly
         1. sampling a point (with probability goal_bias, sample the goal itself),
         2. finding the nearest tree node,
         3. steering at most `step` metres toward the sample,
         4. adding the new node if the edge is collision-free,
       and stop as soon as a node can be connected to the goal.
RRT* : same tree growth, plus
         * choose-parent: connect the new node to the neighbour (within a radius
           r(n) that shrinks with the number of nodes n) giving the lowest
           cost-from-start,
         * rewire: for each neighbour, re-parent it through the new node if that
           lowers its cost (remember that its descendants' costs change too),
         * keep sampling for the whole iteration budget and return the best path.

Return a PlanResult (planners/base.py):
    PlanStatus.OK            path = [(x, y), ...] from start to goal
    PlanStatus.GOAL_OCCUPIED goal is not collision-free
    PlanStatus.NO_PATH       iteration budget spent without reaching the goal
and include in `info`: "iterations", "nodes", and "tree_edges" (a list of
((x0, y0), (x1, y1)) pairs) so the navigator can draw your tree.

Collision checking (mp2nav/occupancy_grid.py)
---------------------------------------------
    costmap.is_free(x, y, min_clearance=None)
    costmap.segment_free(p, q, min_clearance=None)
    costmap.clearance(x, y)          costmap.bounds -> (xmin, xmax, ymin, ymax)
    costmap.free_area()              (for the RRT* radius formula)

`clearance` below is the extra margin to demand of tree edges. Raw RRT edges
hug obstacles and a path follower cuts corners between waypoints, so checking
edges with only the robot radius tends to end in collisions. If the start or
goal itself has less clearance than that, relax the check for edges that touch it.

Use self.rng (a numpy Generator) for all randomness so runs are repeatable
for a given seed.
"""

import math  # noqa: F401

import numpy as np

from .base import GlobalPlanner, PlanResult, PlanStatus


class RRTPlanner(GlobalPlanner):
    name = "rrt"

    def __init__(self, costmap, step=0.30, goal_bias=0.10, max_iter=6000,
                 clearance=0.18, seed=None, shortcut=False, star=False,
                 rewire_radius_max=1.0, **params):
        super().__init__(costmap, **params)
        self.step = step
        self.goal_bias = goal_bias
        self.max_iter = max_iter
        self.clearance = clearance
        self.shortcut = shortcut            # optional (bonus): line-of-sight path shortcutting
        self.star = star                    # True -> RRT* behaviour
        self.rewire_radius_max = rewire_radius_max
        self.rng = np.random.default_rng(seed)

    def reseed(self, seed):
        """Called by the batch runner before each repeat."""
        self.rng = np.random.default_rng(seed)

    def plan(self, start, goal):
        """start, goal: (x, y) in metres. Returns a PlanResult."""
        
        cm = self.costmap
        start = tuple(start)
        goal = tuple(goal)

        # Check whether the goal is occupied
        if not cm.is_free(*goal):
            return PlanResult(
                None, PlanStatus.GOAL_OCCUPIED,
                {"iterations": 0, "nodes": 0, "tree_edges": []}
            )

        if not cm.is_free(*start):
            return PlanResult(
                None, PlanStatus.START_OCCUPIED,
                {"iterations": 0, "nodes": 0, "tree_edges": []}
            )

        nodes = [start]
        parents = [-1]
        costs = [0.0]
        goal_candidates = []

        xmin, xmax, ymin, ymax = cm.bounds

        def distance(a, b):
            return math.hypot(b[0] - a[0], b[1] - a[1])

        # Check whether an edge is collision-free
        def edge_free(a, b):
            margin = self.clearance

            if a == start or a == goal:
                margin = min(margin, cm.clearance(*a))

            if b == start or b == goal:
                margin = min(margin, cm.clearance(*b))

            return cm.segment_free(
                a, b, min_clearance=margin
            )

        # Update descendant costs after rewiring
        def update_descendants(index, difference):
            stack = [index]

            while stack:
                parent = stack.pop()

                for j in range(len(parents)):
                    if parents[j] == parent:
                        costs[j] += difference
                        stack.append(j)

        def make_result(index, iterations):
            path = [goal]

            while index != -1:
                if nodes[index] != path[-1]:
                    path.append(nodes[index])

                index = parents[index]

            path.reverse()

            # Optional path shortcutting
            if self.shortcut:
                shortened = [path[0]]
                i = 0

                while i < len(path) - 1:
                    j = len(path) - 1

                    while j > i + 1:
                        if edge_free(path[i], path[j]):
                            break
                        j -= 1

                    shortened.append(path[j])
                    i = j

                path = shortened

            tree_edges = [
                (nodes[parents[i]], nodes[i])
                for i in range(1, len(nodes))
            ]

            return PlanResult(
                path, PlanStatus.OK,
                {
                    "iterations": iterations,
                    "nodes": len(nodes),
                    "tree_edges": tree_edges
                }
            )

        # Check for a direct connection to the goal
        if distance(start, goal) <= self.step:
            if edge_free(start, goal):
                goal_candidates.append(0)

                if not self.star:
                    return make_result(0, 0)

        # Grow the tree
        for iteration in range(self.max_iter):

            # Random sampling with goal bias
            if self.rng.random() < self.goal_bias:
                sample = goal
            else:
                sample = (
                    self.rng.uniform(xmin, xmax),
                    self.rng.uniform(ymin, ymax)
                )

            # Find the nearest existing node
            node_array = np.asarray(nodes)
            distances = np.linalg.norm(
                node_array - np.asarray(sample), axis=1
            )

            nearest = int(np.argmin(distances))
            nearest_point = nodes[nearest]

            d = distance(nearest_point, sample)

            if d < 1e-9:
                continue

            # Move toward the sample by at most step metres
            scale = min(self.step, d) / d

            new_point = (
                nearest_point[0]
                + scale * (sample[0] - nearest_point[0]),
                nearest_point[1]
                + scale * (sample[1] - nearest_point[1])
            )

            if not edge_free(nearest_point, new_point):
                continue

            best_parent = nearest
            best_cost = costs[nearest] + distance(
                nearest_point, new_point
            )

            nearby = []

            # RRT*: choose the lowest-cost parent
            if self.star:
                n = len(nodes) + 1

                gamma = 2.0 * math.sqrt(
                    1.5 * cm.free_area() / math.pi
                )

                radius = min(
                    self.rewire_radius_max,
                    gamma * math.sqrt(math.log(n) / n)
                )

                nearby = [
                    int(i) for i in np.where(
                        np.linalg.norm(
                            node_array - np.asarray(new_point),
                            axis=1
                        ) <= radius
                    )[0]
                ]

                for i in nearby:
                    candidate_cost = costs[i] + distance(
                        nodes[i], new_point
                    )

                    if candidate_cost < best_cost:
                        if edge_free(nodes[i], new_point):
                            best_parent = i
                            best_cost = candidate_cost

            # Add the new node to the tree
            new_index = len(nodes)

            nodes.append(new_point)
            parents.append(best_parent)
            costs.append(best_cost)

            # RRT*: rewire nearby nodes
            if self.star:
                for i in nearby:

                    if i == 0 or i == best_parent:
                        continue

                    new_cost = best_cost + distance(
                        new_point, nodes[i]
                    )

                    if new_cost < costs[i]:
                        if edge_free(new_point, nodes[i]):
                            difference = new_cost - costs[i]

                            parents[i] = new_index
                            costs[i] = new_cost

                            update_descendants(i, difference)

            # Check whether the goal can be reached
            if distance(new_point, goal) <= self.step:
                if edge_free(new_point, goal):

                    goal_candidates.append(new_index)

                    # Standard RRT stops at the first solution
                    if not self.star:
                        return make_result(
                            new_index, iteration + 1
                        )

        # RRT*: return the best path after all iterations
        if goal_candidates:
            best = min(
                goal_candidates,
                key=lambda i: costs[i]
                + distance(nodes[i], goal)
            )

            return make_result(best, self.max_iter)

        # No path found within the iteration budget
        tree_edges = [
            (nodes[parents[i]], nodes[i])
            for i in range(1, len(nodes))
        ]

        return PlanResult(
            None, PlanStatus.NO_PATH,
            {
                "iterations": self.max_iter,
                "nodes": len(nodes),
                "tree_edges": tree_edges
            }
        )

class RRTStarPlanner(RRTPlanner):
    name = "rrtstar"

    def __init__(self, costmap, max_iter=5000, **params):
        params["star"] = True
        super().__init__(costmap, max_iter=max_iter, **params)
