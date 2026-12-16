#!/usr/bin/env python3
"""Run the batch evaluation headless for one or more worlds.  [PROVIDED]

    python3 tools/run_batch.py                       # all worlds, all planners
    python3 tools/run_batch.py --worlds open_arena --planners astar,apf
    python3 tools/run_batch.py --repeats 5 --follower pid
    python3 tools/run_batch.py --show                # watch it run (rendering on)

Results are appended to logs/<world>_results.csv (delete logs/ for a clean run).
Then run tools/summarize.py to build the comparison tables and plots.

You can do the same thing from the Webots GUI: set the robot's controllerArgs
to "--mode=batch" (plus any options) and press play.

Finding Webots: set WEBOTS_HOME, or the script tries the usual install paths.
On Linux without a display it wraps the call in xvfb-run if available.
"""

import argparse
import os
import platform
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WORLDS = ["open_arena", "static_obstacles", "corridor_clutter", "unreachable_goal"]


def find_webots():
    home = os.environ.get("WEBOTS_HOME")
    cands = []
    if home:
        cands += [os.path.join(home, "webots"), os.path.join(home, "msys64", "mingw64", "bin", "webots.exe"),
                  os.path.join(home, "Contents", "MacOS", "webots")]
    cands += ["/usr/local/bin/webots", "/usr/local/webots/webots", "/snap/bin/webots",
              "/Applications/Webots.app/Contents/MacOS/webots",
              r"C:\Program Files\Webots\msys64\mingw64\bin\webots.exe"]
    w = shutil.which("webots")
    if w:
        cands.insert(0, w)
    for c in cands:
        if c and os.path.exists(c):
            return c
    sys.exit("Could not find Webots; set WEBOTS_HOME to its install directory.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", default=",".join(WORLDS))
    ap.add_argument("--planners", default="astar,rrt,rrtstar,apf")
    ap.add_argument("--follower", default="pure_pursuit")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--trials", default=None, help="comma-separated trial names")
    ap.add_argument("--show", action="store_true", help="render (slower) instead of headless")
    args = ap.parse_args()

    webots = find_webots()
    env = dict(os.environ, MP2_MODE="batch", MP2_PLANNERS=args.planners,
               MP2_FOLLOWER=args.follower, MP2_REPEATS=str(args.repeats))
    if args.trials:
        env["MP2_TRIALS"] = args.trials
    if not args.show:
        env["MP2_FAST"] = "1"
    for w in args.worlds.split(","):
        cmd = [webots, "--batch", "--stdout", "--stderr",
               "--mode=fast" if not args.show else "--mode=realtime"]
        if not args.show:
            cmd += ["--no-rendering", "--minimize"]
        cmd.append(os.path.join(ROOT, "worlds", w + ".wbt"))
        if (platform.system() == "Linux" and not args.show and not os.environ.get("DISPLAY")
                and shutil.which("xvfb-run")):
            cmd = ["xvfb-run", "-a"] + cmd
        print(">>>", w, flush=True)
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1)
        for line in proc.stdout:
            if line.startswith(("RESULT", "BATCH", "[navigator")) or "Error" in line or "Traceback" in line:
                print(line.rstrip(), flush=True)
        proc.wait()


if __name__ == "__main__":
    main()
