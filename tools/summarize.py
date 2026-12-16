#!/usr/bin/env python3
"""Aggregate batch results into comparison tables and figures.  [PROVIDED]

    python3 tools/summarize.py            # reads logs/*_results.csv

Writes
    logs/summary.md               markdown tables (paste into your report)
    logs/summary.csv              one row per world x planner x follower
    logs/summary_metrics.png      bar charts of every comparison metric
    logs/trajectories_<world>.png executed paths of each planner, per trial

"Success" counts a trial as correct when the robot reached a reachable goal,
or when the navigator reported UNREACHABLE for an unreachable one.
Time, length and smoothness are averaged over successful *reaching* trials only.
"""

import csv
import glob
import math
import os
import sys
from collections import OrderedDict, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LOGS = os.path.join(ROOT, "logs")
sys.path.insert(0, os.path.join(ROOT, "controllers", "mp2_navigator"))

PLANNER_ORDER = ["astar", "rrt", "rrtstar", "apf"]
PLANNER_LABEL = {"astar": "A*", "rrt": "RRT", "rrtstar": "RRT*", "apf": "APF"}
PLANNER_COLOR = {"astar": "#2a78d6", "rrt": "#eb6834", "rrtstar": "#1baf7a", "apf": "#eda100"}
WORLD_ORDER = ["open_arena", "static_obstacles", "corridor_clutter", "unreachable_goal"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def load():
    rows = []
    for path in sorted(glob.glob(os.path.join(LOGS, "*_results.csv"))):
        with open(path) as f:
            rows += [r for r in csv.DictReader(f) if r["trial"] != "interactive"]
    return rows


def aggregate(rows):
    groups = OrderedDict()
    for r in rows:
        groups.setdefault((r["world"], r["planner"], r["follower"]), []).append(r)
    out = []
    for (w, p, fo), rs in groups.items():
        reach_ok = [r for r in rs if r["expect"] == "reach" and r["status"] == "SUCCEEDED"]
        statuses = defaultdict(int)
        for r in rs:
            statuses[r["status"]] += 1
        ratio = [fnum(r["executed_length_m"]) / fnum(r["straight_line_m"]) for r in reach_ok
                 if fnum(r["executed_length_m"]) and fnum(r["straight_line_m"])]
        out.append(OrderedDict(
            world=w, planner=p, follower=fo, n=len(rs),
            success_rate=sum(int(r["success"]) for r in rs) / len(rs),
            outcomes=" ".join("%s:%d" % kv for kv in sorted(statuses.items())),
            time_to_goal_s=mean([fnum(r["time_to_goal_s"]) for r in reach_ok]),
            executed_length_m=mean([fnum(r["executed_length_m"]) for r in reach_ok]),
            length_ratio=mean(ratio),
            planned_length_m=mean([fnum(r["planned_length_m"]) for r in reach_ok]),
            executed_curvature=mean([fnum(r["executed_mean_abs_curvature"]) for r in reach_ok]),
            angular_velocity_std=mean([fnum(r["angular_velocity_std"]) for r in reach_ok]),
            angular_accel_rms=mean([fnum(r["angular_accel_rms"]) for r in reach_ok]),
            planning_time_ms=mean([fnum(r["planning_time_ms"]) for r in rs]),
            min_clearance_m=mean([fnum(r["min_clearance_m"]) for r in reach_ok]),
        ))
    key = lambda d: (WORLD_ORDER.index(d["world"]) if d["world"] in WORLD_ORDER else 99,
                     PLANNER_ORDER.index(d["planner"]) if d["planner"] in PLANNER_ORDER else 99,
                     d["follower"])
    return sorted(out, key=key)


def fmt(v, nd=2):
    if v is None:
        return "-"
    if isinstance(v, float):
        return ("%." + str(nd) + "f") % v
    return str(v)


def write_tables(summary):
    cols = [("planner", "Planner"), ("follower", "Follower"), ("n", "n"),
            ("success_rate", "Success"), ("time_to_goal_s", "Time [s]"),
            ("executed_length_m", "Length [m]"), ("length_ratio", "Length / straight"),
            ("executed_curvature", "Mean abs curvature [1/m]"),
            ("angular_velocity_std", "Std omega [rad/s]"),
            ("planning_time_ms", "Planning [ms]"), ("outcomes", "Outcomes")]
    lines = ["# Mini-project 2 -- planner comparison", ""]
    for w in WORLD_ORDER + sorted({s["world"] for s in summary} - set(WORLD_ORDER)):
        ss = [s for s in summary if s["world"] == w]
        if not ss:
            continue
        lines += ["## %s" % w, "",
                  "| " + " | ".join(c[1] for c in cols) + " |",
                  "|" + "---|" * len(cols)]
        for s in ss:
            vals = []
            for k, _ in cols:
                v = s[k]
                if k == "planner":
                    v = PLANNER_LABEL.get(v, v)
                elif k == "success_rate":
                    v = "%d%%" % round(100 * v)
                vals.append(fmt(v, 0 if k == "planning_time_ms" else 2))
            lines.append("| " + " | ".join(vals) + " |")
        lines.append("")
    with open(os.path.join(LOGS, "summary.md"), "w") as f:
        f.write("\n".join(lines))
    with open(os.path.join(LOGS, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print("\n".join(lines))


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def plot_metrics(summary, follower="pure_pursuit"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ss = [s for s in summary if s["follower"] in (follower, "-")]
    worlds = [w for w in WORLD_ORDER if any(s["world"] == w for s in ss)]
    planners = [p for p in PLANNER_ORDER if any(s["planner"] == p for s in ss)]
    metrics = [("success_rate", "Success rate", "fraction of trials correct"),
               ("time_to_goal_s", "Time to goal", "s"),
               ("length_ratio", "Path length / straight line", "ratio"),
               ("executed_curvature", "Mean |curvature| of executed path", "1/m"),
               ("angular_velocity_std", "Std of angular velocity", "rad/s"),
               ("planning_time_ms", "Planning time", "ms")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    width = 0.8 / max(1, len(planners))
    x = np.arange(len(worlds))
    for ax, (key, title, unit) in zip(axes.flat, metrics):
        for k, p in enumerate(planners):
            vals = []
            for w in worlds:
                m = [s for s in ss if s["world"] == w and s["planner"] == p]
                vals.append(m[0][key] if m and m[0][key] is not None else np.nan)
            ax.bar(x + (k - (len(planners) - 1) / 2) * width, vals, width * 0.9,
                   color=PLANNER_COLOR.get(p), label=PLANNER_LABEL.get(p, p), edgecolor="white", lw=1)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_ylabel(unit, fontsize=8, color=INK2)
        ax.set_xticks(x)
        ax.set_xticklabels([w.replace("_", "\n") for w in worlds], fontsize=8)
        _style(ax)
    axes.flat[0].set_ylim(0, 1.05)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(planners), frameon=False, fontsize=9)
    fig.text(0.01, 0.005, "Local controller for A*/RRT/RRT*: %s.  Time, length and smoothness: successful "
             "reaching trials only; missing bar = no successful trial." % follower, fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    out = os.path.join(LOGS, "summary_metrics.png")
    fig.savefig(out, dpi=140)
    print("wrote", out)


def plot_trajectories(rows, follower="pure_pursuit"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mp2nav.occupancy_grid import OccupancyGrid
    for w in WORLD_ORDER:
        wr = [r for r in rows if r["world"] == w and r["follower"] in (follower, "-") and r["repeat"] == "0"]
        if not wr:
            continue
        grid = OccupancyGrid.from_yaml(os.path.join(ROOT, "maps", w + ".yaml"))
        xmin, xmax, ymin, ymax = grid.bounds
        trials = list(OrderedDict.fromkeys(r["trial"] for r in wr))
        fig, axes = plt.subplots(1, len(trials), figsize=(4.6 * len(trials), 4.6), squeeze=False)
        for ax, t in zip(axes[0], trials):
            ax.imshow(np.where(grid.data != 0, 0.15, 1.0), origin="lower", cmap="gray", vmin=0, vmax=1,
                      extent=[xmin, xmax, ymin, ymax], interpolation="nearest")
            labels = []
            for r in [r for r in wr if r["trial"] == t]:
                tag = "%s_%s_%s_%s_r0" % (w, t, r["planner"], r["follower"])
                p = os.path.join(LOGS, "traj", tag + ".csv")
                if not os.path.exists(p):
                    continue
                tr = np.genfromtxt(p, delimiter=",", names=True)
                if tr.size < 2:
                    continue
                c = PLANNER_COLOR.get(r["planner"], "k")
                ax.plot(tr["x"], tr["y"], color=c, lw=2,
                        label="%s (%s)" % (PLANNER_LABEL.get(r["planner"], r["planner"]), r["status"].lower()))
                if r["status"] != "SUCCEEDED":
                    ax.plot(tr["x"][-1], tr["y"][-1], "x", color=c, ms=8, mew=2)
            gr = [r for r in wr if r["trial"] == t][0]
            ax.set_title(t, fontsize=10, color=INK, loc="left")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, frameon=False)
        fig.suptitle(w, fontsize=11, color=INK, x=0.01, ha="left")
        fig.tight_layout()
        out = os.path.join(LOGS, "trajectories_%s.png" % w)
        fig.savefig(out, dpi=120)
        print("wrote", out)


def main():
    rows = load()
    if not rows:
        sys.exit("no results in logs/ -- run tools/run_batch.py first")
    summary = aggregate(rows)
    write_tables(summary)
    plot_metrics(summary)
    plot_trajectories(rows)


if __name__ == "__main__":
    main()
