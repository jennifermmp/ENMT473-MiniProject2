"""Visualisation: lines in the 3-D scene and a 2-D map overlay.  [PROVIDED]

SceneViz   draws the global plan, the RRT tree and the robot's trail directly
           in the Webots 3-D view (thin lines just above the floor).
MapOverlay draws the costmap, plan, trail, laser points, robot and goal on
           the robot's `map_display` Display device. Webots shows it as an
           overlay window in the 3-D view (double-click it to enlarge). Show
           it in your demo video.
"""

import math

import numpy as np

# colours (r, g, b) in 0..1 for the 3-D scene
PLAN_COLORS = {                       # same colours as tools/summarize.py
    "astar": (0x2a / 255, 0x78 / 255, 0xd6 / 255),
    "rrt": (0xeb / 255, 0x68 / 255, 0x34 / 255),
    "rrtstar": (0x1b / 255, 0xaf / 255, 0x7a / 255),
    "apf": (0xed / 255, 0xa1 / 255, 0x00 / 255),
}


def _hex(rgb):
    r, g, b = (int(max(0, min(255, round(255 * c)))) for c in rgb)
    return (r << 16) | (g << 8) | b


class SceneViz:
    Z = 0.012   # height of drawn lines above the floor

    def __init__(self, supervisor):
        self.sv = supervisor
        self.root_children = supervisor.getRoot().getField("children")
        self._trail_point = None
        self._trail_index = None
        self._trail_n = 0
        self._last_trail = None

    # -- helpers -------------------------------------------------------------
    def _remove(self, def_name):
        node = self.sv.getFromDef(def_name)
        if node is not None:
            node.remove()

    def _lineset(self, def_name, points, index, rgb, z):
        pts = " ".join("%.3f %.3f 0" % (p[0], p[1]) for p in points)
        idx = " ".join(str(i) for i in index)
        r, g, b = rgb
        node = (
            "DEF %s Pose { translation 0 0 %.3f children [ Shape { "
            "appearance Appearance { material Material { diffuseColor 0 0 0 emissiveColor %.3f %.3f %.3f } } "
            "geometry IndexedLineSet { coord Coordinate { point [ %s ] } coordIndex [ %s ] } } ] }"
            % (def_name, z, r, g, b, pts, idx)
        )
        self.root_children.importMFNodeFromString(-1, node)

    # -- public API ------------------------------------------------------------
    def draw_path(self, path, planner="astar", width=0.035):
        """Draw (or replace) the global plan as a flat ribbon `width` metres wide."""
        self._remove("MP2_PATH")
        if path is None or len(path) < 2:
            return
        verts, faces = [], []
        for (ax, ay), (bx, by) in zip(path[:-1], path[1:]):
            L = math.hypot(bx - ax, by - ay)
            if L < 1e-6:
                continue
            nx, ny = -(by - ay) / L * width / 2, (bx - ax) / L * width / 2
            k = len(verts)
            verts += [(ax + nx, ay + ny), (bx + nx, by + ny), (bx - nx, by - ny), (ax - nx, ay - ny)]
            faces += [k, k + 3, k + 2, k + 1, -1]          # counter-clockwise seen from above
        pts = " ".join("%.3f %.3f 0" % v for v in verts)
        r, g, b = PLAN_COLORS.get(planner, (1, 1, 0))
        node = (
            "DEF MP2_PATH Pose { translation 0 0 %.3f children [ Shape { "
            "appearance Appearance { material Material { diffuseColor 0 0 0 emissiveColor %.3f %.3f %.3f } } "
            "geometry IndexedFaceSet { coord Coordinate { point [ %s ] } coordIndex [ %s ] } } ] }"
            % (self.Z + 0.004, r, g, b, pts, " ".join(map(str, faces))))
        self.root_children.importMFNodeFromString(-1, node)

    def draw_tree(self, edges):
        """Draw (or replace) a tree given as a list of ((x0, y0), (x1, y1))."""
        self._remove("MP2_TREE")
        if not edges:
            return
        pts, idx = [], []
        for a, b in edges:
            k = len(pts)
            pts += [a, b]
            idx += [k, k + 1, -1]
        self._lineset("MP2_TREE", pts, idx, (0.62, 0.62, 0.62), self.Z)

    def clear_plan(self):
        self._remove("MP2_PATH")
        self._remove("MP2_TREE")

    def reset_trail(self):
        self._remove("MP2_TRAIL")
        self._trail_point = None
        self._trail_n = 0
        self._last_trail = None

    def add_trail_point(self, x, y, min_spacing=0.03):
        """Append the robot's position to its trail (a growing polyline)."""
        if self._last_trail is not None and math.hypot(x - self._last_trail[0], y - self._last_trail[1]) < min_spacing:
            return
        self._last_trail = (x, y)
        if self._trail_point is None:
            self._lineset("MP2_TRAIL", [(x, y), (x, y)], [0, 1], (0.95, 0.15, 0.15), self.Z + 0.002)
            node = self.sv.getFromDef("MP2_TRAIL")
            ils = node.getField("children").getMFNode(0).getField("geometry").getSFNode()
            self._trail_point = ils.getField("coord").getSFNode().getField("point")
            self._trail_index = ils.getField("coordIndex")
            self._trail_n = 2
            return
        self._trail_point.insertMFVec3f(-1, [x, y, 0.0])
        self._trail_index.insertMFInt32(-1, self._trail_n)
        self._trail_n += 1


class MapOverlay:
    """2-D map view on the robot's Display device."""

    SCALE = 2   # display pixels per map cell (must match tools/make_worlds.py)

    def __init__(self, display, costmap):
        self.d = display
        self.cm = costmap
        self.ok = display is not None
        if not self.ok:
            return
        self.W, self.H = display.getWidth(), display.getHeight()
        self.s = self.W / costmap.width
        self._bg = self._make_background()
        self._bg_plan = None
        self.d.setFont("Lucida Console", 10, False)

    # -- pixel transforms ------------------------------------------------------
    def px(self, x, y):
        ox, oy = self.cm.grid.origin
        r = self.cm.resolution
        return (int((x - ox) / r * self.s), int(self.H - (y - oy) / r * self.s))

    def _make_background(self):
        cm = self.cm
        cost = cm.cost
        rgb = np.empty(cost.shape + (3,), dtype=np.float64)
        # free -> white, inflation -> light blue gradient, lethal -> pink, obstacle -> black
        base = np.array([1.0, 1.0, 1.0])
        infl = np.array([0.55, 0.75, 1.0])
        rgb[:] = base
        rgb = rgb * (1 - cost[..., None]) + infl * cost[..., None]
        rgb[cm.lethal] = (1.0, 0.75, 0.80)
        rgb[cm.grid.data != 0] = (0.05, 0.05, 0.05)
        img = (np.flipud(rgb) * 255).astype(np.uint8)
        img = np.repeat(np.repeat(img, self.SCALE, axis=0), self.SCALE, axis=1)
        img = img[: self.H, : self.W]
        bgra = np.dstack([img[..., 2], img[..., 1], img[..., 0], np.full(img.shape[:2], 255, np.uint8)])
        return self.d.imageNew(bgra.tobytes(), self.d.BGRA, img.shape[1], img.shape[0])

    def _polyline(self, pts, color):
        if pts is None or len(pts) < 2:
            return
        self.d.setColor(color)
        prev = self.px(*pts[0])
        for p in pts[1:]:
            q = self.px(*p)
            self.d.drawLine(prev[0], prev[1], q[0], q[1])
            prev = q

    # -- public API --------------------------------------------------------------
    def set_plan(self, path=None, tree_edges=None, planner="astar"):
        """Bake the plan (and optional tree) into the overlay background."""
        if not self.ok:
            return
        if self._bg_plan is not None:
            self.d.imageDelete(self._bg_plan)
            self._bg_plan = None
        if path is None and not tree_edges:
            return
        self.d.imagePaste(self._bg, 0, 0, False)
        if tree_edges:
            self.d.setColor(0x999999)
            for a, b in tree_edges:
                p, q = self.px(*a), self.px(*b)
                self.d.drawLine(p[0], p[1], q[0], q[1])
        if path is not None:
            self._polyline(path, _hex(PLAN_COLORS.get(planner, (1, 1, 0))))
        self._bg_plan = self.d.imageCopy(0, 0, self.W, self.H)

    def update(self, pose, goal=None, trail=None, scan_world=None, carrot=None, text=None):
        if not self.ok:
            return
        self.d.imagePaste(self._bg_plan if self._bg_plan is not None else self._bg, 0, 0, False)
        if trail is not None and len(trail) > 1:
            self._polyline(trail[::2] + [trail[-1]], 0xE02020)
        if scan_world is not None and len(scan_world):
            self.d.setColor(0xFF00FF)
            for x, y in scan_world[::2]:
                u, v = self.px(x, y)
                self.d.fillRectangle(u, v, 2, 2)
        if goal is not None:
            u, v = self.px(*goal)
            self.d.setColor(0xD01010)
            self.d.fillOval(u, v, 5, 5)
            self.d.setColor(0xFFFFFF)
            self.d.fillOval(u, v, 2, 2)
        if carrot is not None:
            u, v = self.px(*carrot)
            self.d.setColor(0x00A000)
            self.d.fillOval(u, v, 3, 3)
        x, y, th = pose
        u, v = self.px(x, y)
        rad = max(3, int(0.105 / self.cm.resolution * self.s))
        self.d.setColor(0x202020)
        self.d.fillOval(u, v, rad, rad)
        hx, hy = self.px(x + 0.2 * math.cos(th), y + 0.2 * math.sin(th))
        self.d.setColor(0xFFD000)
        self.d.drawLine(u, v, hx, hy)
        if text:
            self.d.setColor(0x000000)
            for i, line in enumerate(text.split("\n")):
                self.d.drawText(line, 4, 4 + 12 * i)
