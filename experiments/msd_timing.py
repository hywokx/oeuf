"""Running time of MSD (mixed-integer program, solver HiGHS) on the datasets of the paper, one run at a time.
Each run is appended to results/msd_runs.csv, so the script can be interrupted and resumed.
In the paper: median of 5 runs, time limit 1,200 s, except ACS Income (median of 3 runs, limit 4,000 s; one run
takes about 50 minutes).

Usage: python experiments/msd_timing.py [--reps 5] [--time-limit 1200] [--datasets ...]
"""
import argparse
import csv
import os
import time

import _common as C
from oeuf import data
from oeuf.msd import run_msd

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
C.datasets_arg(ap, "student,bar_pass,adult,acs_travel_time,acs_mobility,acs_public_coverage,acs_employment")
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--time-limit", type=int, default=1200)
A = ap.parse_args()
path = C.out("msd_runs.csv")
FIELDS = ["dataset", "rep", "group", "spsf", "time", "optimal", "termination", "obj_lb", "obj_ub", "gap", "solve_time",
          "error", "time_limit"]
if not os.path.exists(path):
    with open(path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=FIELDS).writeheader()
inputs = {n: data.load(n) for n in A.datasets.split(",")}
for rep in range(1, A.reps + 1):
    for name, a in inputs.items():
        r = run_msd(a.raw, a.pred, a.attributes, A.time_limit)
        with open(path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writerow(dict(dataset=name, rep=rep, time_limit=A.time_limit, **r))
        print(time.strftime("%H:%M:%S"), f"rep {rep} {name:20s} {r['group']!r} SPSF={r['spsf']} "
              f"t={r['time']:.1f}s optimal={r['optimal']} {r['error']}", flush=True)
