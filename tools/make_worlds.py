#!/usr/bin/env python3
"""Generate the Webots worlds, occupancy-grid maps and trial list.

    python3 tools/make_worlds.py            # regenerate everything
    python3 tools/make_worlds.py --preview  # also write docs/map_previews.png

Edit tools/scenarios.py to change or add worlds, then re-run this script.
The maps written here are the static, already-built maps the robot is given.
"""

import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from scenarios import OBSTACLE_HEIGHT, WORLDS  # noqa: E402

RESOLUTION = 0.05      # m / cell
MAP_MARGIN = 0.10      # m of wall drawn around the floor
WALL_HEIGHT = 0.30
SUPERSAMPLE = 5        # samples per cell side when rasterising
DISPLAY_SCALE = 2      # overlay pixels per map cell

PROTO_BASE = "https://raw.githubusercontent.com/cyberbotics/webots/R2025a/projects"
EXTERNPROTOS = [
    "objects/backgrounds/protos/TexturedBackground.proto",
    "objects/backgrounds/protos/TexturedBackgroundLight.proto",
    "objects/floors/protos/RectangleArena.proto",
    "robots/robotis/turtlebot/protos/TurtleBot3Burger.proto",
    "devices/robotis/protos/RobotisLds01.proto",
]


# --------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------
def inside_obstacle(ob, X, Y):
    """Vectorised point-in-obstacle test for arrays X, Y."""
    cx, cy = ob["c"]
    if ob["type"] == "cyl":
        return (X - cx) ** 2 + (Y - cy) ** 2 <= ob["r"] ** 2
    sx, sy = ob["size"]
    c, s = math.cos(ob["yaw"]), math.sin(ob["yaw"])
    dx, dy = X - cx, Y - cy
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    return (np.abs(lx) <= sx / 2) & (np.abs(ly) <= sy / 2)


def rasterise(world):
    sx, sy = world["size"]
    x0, y0 = -sx / 2 - MAP_MARGIN, -sy / 2 - MAP_MARGIN
    W = int(round((sx + 2 * MAP_MARGIN) / RESOLUTION))
    H = int(round((sy + 2 * MAP_MARGIN) / RESOLUTION))
    k = SUPERSAMPLE
    offs = (np.arange(k) + 0.5) / k * RESOLUTION
    occ = np.zeros((H, W), dtype=bool)
    ix = np.arange(W) * RESOLUTION + x0
    iy = np.arange(H) * RESOLUTION + y0
    for ox in offs:
        for oy in offs:
            X, Y = np.meshgrid(ix + ox, iy + oy)       # shape (H, W), row = y index
            hit = (np.abs(X) > sx / 2) | (np.abs(Y) > sy / 2)
            for ob in world["obstacles"]:
                hit |= inside_obstacle(ob, X, Y)
            occ |= hit
    return occ, (x0, y0)


def write_map(world, occ, origin, map_dir):
    name = world["name"]
    H, W = occ.shape
    img = np.where(occ, 0, 254).astype(np.uint8)
    img = np.flipud(img)                      # PGM row 0 is the top (max y)
    with open(os.path.join(map_dir, name + ".pgm"), "wb") as f:
        f.write(b"P5\n# mp2 map %s\n%d %d\n255\n" % (name.encode(), W, H))
        f.write(img.tobytes())
    with open(os.path.join(map_dir, name + ".yaml"), "w") as f:
        f.write("image: %s.pgm\n" % name)
        f.write("mode: trinary\n")
        f.write("resolution: %.3f\n" % RESOLUTION)
        f.write("origin: [%.3f, %.3f, 0.0]\n" % origin)
        f.write("negate: 0\n")
        f.write("occupied_thresh: 0.65\n")
        f.write("free_thresh: 0.25\n")


# --------------------------------------------------------------------------
# world-file writer
# --------------------------------------------------------------------------
def axis_angle_from_matrix(R):
    angle = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2)))
    if abs(angle) < 1e-9:
        return (0.0, 0.0, 1.0, 0.0)
    ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    ax /= np.linalg.norm(ax)
    return (ax[0], ax[1], ax[2], angle)


def viewpoint(world):
    sx, sy = world["size"]
    pitch = math.radians(60)
    d = 1.45 * max(sx, sy) + 1.5
    Rz = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
    Ry = np.array([[math.cos(pitch), 0, math.sin(pitch)],
                   [0, 1, 0],
                   [-math.sin(pitch), 0, math.cos(pitch)]])
    aa = axis_angle_from_matrix(Rz @ Ry)
    pos = (0.0, -d * math.cos(pitch), d * math.sin(pitch))
    return aa, pos


COLORS = {"box": (0.55, 0.42, 0.30), "cyl": (0.25, 0.45, 0.70)}


def obstacle_node(ob, idx):
    cx, cy = ob["c"]
    h = OBSTACLE_HEIGHT
    if ob["type"] == "cyl":
        geom = "Cylinder { height %.3f radius %.3f }" % (h, ob["r"])
        rot = "0 0 1 0"
    else:
        geom = "Box { size %.3f %.3f %.3f }" % (ob["size"][0], ob["size"][1], h)
        rot = "0 0 1 %.6f" % ob["yaw"]
    r, g, b = COLORS[ob["type"]]
    return (
        "    Solid {\n"
        "      translation %.4f %.4f %.4f\n"
        "      rotation %s\n"
        "      name \"obstacle_%02d\"\n"
        "      children [ Shape { appearance PBRAppearance { baseColor %.2f %.2f %.2f roughness 0.8 metalness 0 } geometry DEF G%02d %s } ]\n"
        "      boundingObject USE G%02d\n"
        "    }\n" % (cx, cy, h / 2, rot, idx, r, g, b, idx, geom, idx)
    )


def write_world(world, occ_shape, world_dir):
    sx, sy = world["size"]
    t0 = world["trials"][0]
    x, y, yaw = t0["start"]
    gx, gy = t0["goal"]
    (ax, ay, az, ang), (px, py, pz) = viewpoint(world)
    H, W = occ_shape
    lines = ["#VRML_SIM R2025a utf8", ""]
    lines += ['EXTERNPROTO "%s/%s"' % (PROTO_BASE, p) for p in EXTERNPROTOS]
    lines += [
        "",
        "WorldInfo {",
        "  info [",
        '    "ENMT473 Mini-project 2: %s"' % world["title"],
        '    "Generated by tools/make_worlds.py -- edit tools/scenarios.py, not this file."',
        "  ]",
        '  title "MP2 %s"' % world["name"],
        "  basicTimeStep 32",
        "}",
        "Viewpoint {",
        "  orientation %.6f %.6f %.6f %.6f" % (ax, ay, az, ang),
        "  position %.3f %.3f %.3f" % (px, py, pz),
        "}",
        "TexturedBackground {",
        "}",
        "TexturedBackgroundLight {",
        "}",
        "RectangleArena {",
        "  floorSize %.2f %.2f" % (sx, sy),
        "  floorTileSize 0.5 0.5",
        "  wallThickness 0.05",
        "  wallHeight %.2f" % WALL_HEIGHT,
        "}",
        "DEF OBSTACLES Group {",
        "  children [",
    ]
    body = "\n".join(lines) + "\n"
    for i, ob in enumerate(world["obstacles"]):
        body += obstacle_node(ob, i)
    body += "  ]\n}\n"
    # Goal marker: a flat disc on the floor plus a floating cone well above the
    # lidar's scan plane (~0.17 m), so the lidar never sees it. Drag it in the
    # 3D view to give the robot a new goal.
    body += (
        "DEF GOAL Solid {\n"
        "  translation %.3f %.3f 0\n"
        "  name \"goal marker\"\n"
        "  children [\n"
        "    Pose { translation 0 0 0.002 children [ Shape { appearance PBRAppearance { baseColor 0.9 0.1 0.1 roughness 1 metalness 0 emissiveColor 0.4 0 0 } geometry Cylinder { height 0.003 radius 0.09 } } ] }\n"
        "    Pose { translation 0 0 0.42 rotation 1 0 0 3.14159 children [ Shape { appearance PBRAppearance { baseColor 0.9 0.1 0.1 roughness 1 metalness 0 emissiveColor 0.4 0 0 } geometry Cone { bottomRadius 0.06 height 0.14 } } ] }\n"
        "  ]\n"
        "}\n" % (gx, gy)
    )
    body += (
        "DEF ROBOT TurtleBot3Burger {\n"
        "  translation %.3f %.3f 0\n"
        "  rotation 0 0 1 %.6f\n"
        "  controller \"mp2_navigator\"\n"
        "  controllerArgs [\n"
        "    \"--mode=interactive\"\n"
        "    \"--planner=astar\"\n"
        "    \"--follower=pure_pursuit\"\n"
        "  ]\n"
        "  supervisor TRUE\n"
        "  extensionSlot [\n"
        "    RobotisLds01 {\n"
        "    }\n"
        "    Display {\n"
        "      name \"map_display\"\n"
        "      width %d\n"
        "      height %d\n"
        "    }\n"
        "  ]\n"
        "}\n" % (x, y, yaw, W * DISPLAY_SCALE, H * DISPLAY_SCALE)
    )
    with open(os.path.join(world_dir, world["name"] + ".wbt"), "w") as f:
        f.write(body)


def preview(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(results), figsize=(4.2 * len(results), 4.2))
    for axh, (world, occ, origin) in zip(axes, results):
        H, W = occ.shape
        ext = [origin[0], origin[0] + W * RESOLUTION, origin[1], origin[1] + H * RESOLUTION]
        axh.imshow(occ, origin="lower", extent=ext, cmap="Greys", interpolation="nearest")
        for k, t in enumerate(world["trials"]):
            c = "C%d" % k
            sx_, sy_, syaw = t["start"]
            axh.plot(sx_, sy_, "o", color=c)
            axh.arrow(sx_, sy_, 0.3 * math.cos(syaw), 0.3 * math.sin(syaw), color=c, width=0.02)
            axh.plot(t["goal"][0], t["goal"][1], "*" if t["expect"] == "reach" else "X",
                     color=c, ms=12)
            axh.plot([sx_, t["goal"][0]], [sy_, t["goal"][1]], ":", color=c, lw=1,
                     label=t["name"])
        axh.set_title(world["name"])
        axh.set_aspect("equal")
        axh.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()
    world_dir = os.path.join(ROOT, "worlds")
    map_dir = os.path.join(ROOT, "maps")
    cfg_dir = os.path.join(ROOT, "config")
    for d in (world_dir, map_dir, cfg_dir):
        os.makedirs(d, exist_ok=True)
    trials = {}
    results = []
    for world in WORLDS:
        occ, origin = rasterise(world)
        write_map(world, occ, origin, map_dir)
        write_world(world, occ.shape, world_dir)
        trials[world["name"]] = world["trials"]
        results.append((world, occ, origin))
        print("wrote %-18s map %dx%d cells" % (world["name"], occ.shape[1], occ.shape[0]))
    with open(os.path.join(cfg_dir, "trials.json"), "w") as f:
        json.dump(trials, f, indent=2)
    if args.preview:
        os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
        preview(results, os.path.join(ROOT, "docs", "map_previews.png"))


if __name__ == "__main__":
    main()
