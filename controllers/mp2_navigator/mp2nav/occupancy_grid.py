"""Occupancy-grid map and costmap.  [PROVIDED]

The map is a static, pre-built occupancy grid stored as a .pgm image plus a
.yaml file with its resolution and origin (a common format for robot maps).

Grid conventions:
  * data[iy, ix]: row iy = y index (row 0 is the bottom / origin edge),
    column ix = x index.
  * values: 0 = free, 100 = occupied, -1 = unknown.
  * the world point of cell (ix, iy)'s *centre* is
        origin + ((ix + 0.5) * res, (iy + 0.5) * res).

Costmap layers:
  * distance   - metres from each cell centre to the nearest occupied/unknown cell
  * lethal     - True where distance <= inscribed_radius (the robot's centre
                 cannot be there without the body touching an obstacle)
  * cost       - 1.0 on lethal cells, decaying exponentially to 0.0 at
                 inflation_radius; use it to push paths away from walls.
"""

import heapq
import math
import os

import numpy as np

FREE, OCCUPIED, UNKNOWN = 0, 100, -1


# --------------------------------------------------------------------------
# map file I/O (.pgm image + .yaml metadata)
# --------------------------------------------------------------------------
def _read_simple_yaml(path):
    """Parse the flat key: value YAML of a map file (no PyYAML needed)."""
    out = {}
    with open(path) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line or ":" not in line:
                continue
            k, v = line.split(":", 1)
            v = v.strip()
            if v.startswith("["):
                out[k.strip()] = [float(t) for t in v.strip("[]").split(",")]
            else:
                try:
                    out[k.strip()] = float(v)
                except ValueError:
                    out[k.strip()] = v
    return out


def _read_pgm(path):
    with open(path, "rb") as f:
        data = f.read()
    tokens, i = [], 0
    while len(tokens) < 4:                      # magic, width, height, maxval
        while data[i:i + 1].isspace():
            i += 1
        if data[i:i + 1] == b"#":
            while data[i:i + 1] not in (b"\n", b""):
                i += 1
            continue
        j = i
        while not data[j:j + 1].isspace():
            j += 1
        tokens.append(data[i:j])
        i = j
    if tokens[0] != b"P5":
        raise ValueError("only binary PGM (P5) maps are supported")
    w, h = int(tokens[1]), int(tokens[2])
    pix = np.frombuffer(data[i + 1:i + 1 + w * h], dtype=np.uint8)
    return pix.reshape(h, w)


class OccupancyGrid:
    """A 2-D occupancy grid with world <-> grid conversions."""

    def __init__(self, data, resolution, origin):
        self.data = np.asarray(data, dtype=np.int8)
        self.resolution = float(resolution)
        self.origin = (float(origin[0]), float(origin[1]))
        self.height, self.width = self.data.shape

    @classmethod
    def from_yaml(cls, yaml_path):
        meta = _read_simple_yaml(yaml_path)
        img = _read_pgm(os.path.join(os.path.dirname(yaml_path), meta["image"]))
        img = np.flipud(img).astype(float) / 255.0       # row 0 -> bottom
        p_occ = 1.0 - img if not int(meta.get("negate", 0)) else img
        data = np.full(img.shape, UNKNOWN, dtype=np.int8)
        data[p_occ > meta.get("occupied_thresh", 0.65)] = OCCUPIED
        data[p_occ < meta.get("free_thresh", 0.25)] = FREE
        return cls(data, meta["resolution"], meta["origin"][:2])

    # -- conversions -------------------------------------------------------
    def world_to_grid(self, x, y):
        """World (x, y) -> integer cell (ix, iy). May be out of bounds."""
        return (int(math.floor((x - self.origin[0]) / self.resolution)),
                int(math.floor((y - self.origin[1]) / self.resolution)))

    def grid_to_world(self, ix, iy):
        """Cell (ix, iy) -> world coordinates of the cell centre."""
        return (self.origin[0] + (ix + 0.5) * self.resolution,
                self.origin[1] + (iy + 0.5) * self.resolution)

    def in_bounds(self, ix, iy):
        return 0 <= ix < self.width and 0 <= iy < self.height

    @property
    def bounds(self):
        """(xmin, xmax, ymin, ymax) of the map in world coordinates."""
        return (self.origin[0], self.origin[0] + self.width * self.resolution,
                self.origin[1], self.origin[1] + self.height * self.resolution)


# --------------------------------------------------------------------------
# costmap
# --------------------------------------------------------------------------
def _chamfer_distance(obstacle):
    """Two-pass 8-neighbour chamfer distance transform (in cells).

    Pure Python + NumPy so the project has no SciPy dependency; it runs once
    at start-up on maps of ~150 x 150 cells.
    """
    H, W = obstacle.shape
    INF = 1e9
    d = np.where(obstacle, 0.0, INF)
    a, b = 1.0, math.sqrt(2.0)
    dl = d.tolist()
    for y in range(H):
        row, prev = dl[y], dl[y - 1] if y > 0 else None
        for x in range(W):
            v = row[x]
            if v == 0.0:
                continue
            if x > 0:
                v = min(v, row[x - 1] + a)
            if prev is not None:
                v = min(v, prev[x] + a)
                if x > 0:
                    v = min(v, prev[x - 1] + b)
                if x < W - 1:
                    v = min(v, prev[x + 1] + b)
            row[x] = v
    for y in range(H - 1, -1, -1):
        row, nxt = dl[y], dl[y + 1] if y < H - 1 else None
        for x in range(W - 1, -1, -1):
            v = row[x]
            if v == 0.0:
                continue
            if x < W - 1:
                v = min(v, row[x + 1] + a)
            if nxt is not None:
                v = min(v, nxt[x] + a)
                if x > 0:
                    v = min(v, nxt[x - 1] + b)
                if x < W - 1:
                    v = min(v, nxt[x + 1] + b)
            row[x] = v
    return np.array(dl)


class Costmap:
    """Static + inflation costmap built from an OccupancyGrid."""

    def __init__(self, grid, inscribed_radius=0.12, inflation_radius=0.40,
                 cost_scaling=10.0):
        self.grid = grid
        self.resolution = grid.resolution
        self.inscribed_radius = inscribed_radius
        self.inflation_radius = inflation_radius
        obstacle = grid.data != FREE                     # unknown counts as obstacle
        # distance from cell centre to nearest obstacle cell centre, minus half
        # a cell so it approximates distance to the obstacle *edge*
        d = _chamfer_distance(obstacle) * grid.resolution
        self.distance = np.maximum(d - 0.5 * grid.resolution, 0.0)
        self.distance[obstacle] = 0.0
        self.lethal = self.distance <= inscribed_radius
        cost = np.exp(-cost_scaling * (self.distance - inscribed_radius))
        cost[self.distance >= inflation_radius] = 0.0
        cost[self.lethal] = 1.0
        self.cost = cost

    # -- convenience pass-throughs ------------------------------------------
    @property
    def width(self):
        return self.grid.width

    @property
    def height(self):
        return self.grid.height

    def world_to_grid(self, x, y):
        return self.grid.world_to_grid(x, y)

    def grid_to_world(self, ix, iy):
        return self.grid.grid_to_world(ix, iy)

    def in_bounds(self, ix, iy):
        return self.grid.in_bounds(ix, iy)

    @property
    def bounds(self):
        return self.grid.bounds

    # -- queries -------------------------------------------------------------
    def is_lethal_cell(self, ix, iy):
        return (not self.in_bounds(ix, iy)) or bool(self.lethal[iy, ix])

    def clearance(self, x, y):
        """Distance (m) from world point to the nearest obstacle; 0 if outside map."""
        ix, iy = self.world_to_grid(x, y)
        if not self.in_bounds(ix, iy):
            return 0.0
        return float(self.distance[iy, ix])

    def is_free(self, x, y, min_clearance=None):
        """True if a robot centred at (x, y) is collision-free.

        min_clearance defaults to the inscribed radius; pass a larger value to
        demand an extra safety margin (useful for RRT, whose raw edges hug
        obstacles).
        """
        c = self.inscribed_radius if min_clearance is None else min_clearance
        return self.clearance(x, y) > c

    def segment_free(self, p, q, min_clearance=None, step=None):
        """True if every point on segment p->q passes is_free()."""
        step = 0.5 * self.resolution if step is None else step
        L = math.hypot(q[0] - p[0], q[1] - p[1])
        n = max(1, int(math.ceil(L / step)))
        t = np.linspace(0.0, 1.0, n + 1)
        xs = p[0] + t * (q[0] - p[0])
        ys = p[1] + t * (q[1] - p[1])
        ox, oy = self.grid.origin
        ix = np.floor((xs - ox) / self.resolution).astype(int)
        iy = np.floor((ys - oy) / self.resolution).astype(int)
        if (ix < 0).any() or (iy < 0).any() or (ix >= self.width).any() or (iy >= self.height).any():
            return False
        c = self.inscribed_radius if min_clearance is None else min_clearance
        return bool((self.distance[iy, ix] > c).all())

    def cost_at(self, x, y):
        ix, iy = self.world_to_grid(x, y)
        if not self.in_bounds(ix, iy):
            return 1.0
        return float(self.cost[iy, ix])

    def nearest_free_cell(self, ix, iy, max_radius_m=0.5):
        """Closest non-lethal cell to (ix, iy) by BFS, or None.

        Useful when the robot starts slightly inside the inflated region
        (e.g. after brushing past a wall).
        """
        if self.in_bounds(ix, iy) and not self.lethal[iy, ix]:
            return (ix, iy)
        max_r = int(math.ceil(max_radius_m / self.resolution))
        seen = {(ix, iy)}
        pq = [(0.0, ix, iy)]
        while pq:
            d, cx, cy = heapq.heappop(pq)
            if d > max_r:
                break
            if self.in_bounds(cx, cy) and not self.lethal[cy, cx]:
                return (cx, cy)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    n = (cx + dx, cy + dy)
                    if n not in seen:
                        seen.add(n)
                        heapq.heappush(pq, (math.hypot(n[0] - ix, n[1] - iy), n[0], n[1]))
        return None

    def free_area(self):
        """Area (m^2) of non-lethal space; used by RRT* to size its rewiring ball."""
        return float((~self.lethal).sum()) * self.resolution ** 2
