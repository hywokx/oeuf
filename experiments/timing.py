"""Running times of Table 2 at the maximum depth: OEUF-All, the same enumeration without pruning, the enumeration
by contingency tables (NumPy) and OEUF-Most. Times start from the loaded DataFrame and include building the tables
of the engine. One process, one thread; median of --reps runs.

Outputs (in results/): timing_runs.csv, timing.csv.
Usage: python experiments/timing.py [--reps 5] [--engine proj] [--datasets ...]
"""
import argparse
import statistics
import time

import _common as C
from oeuf import baselines as BL, data, search as S

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
C.datasets_arg(ap)
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--engine", default="proj", choices=list(S.ENGINES))
A = ap.parse_args()
inputs = {n: data.load(n) for n in A.datasets.split(",")}
Eng = S.ENGINES[A.engine]


def timed(fn):
    t = time.perf_counter(); r = fn(); return r, time.perf_counter() - t


METHODS = {
    "oeuf_all": lambda a: S.search_all(Eng(a.X, a.pred, a.selectors), a.max_depth, record=False)["unfair"],
    "no_pruning": lambda a: S.search_all(Eng(a.X, a.pred, a.selectors), a.max_depth, prune=False, record=False)["unfair"],
    "count_tables": lambda a: BL.count_table_numpy(a.X, a.pred, a.selectors, a.max_depth)["unfair"],
    "oeuf_most": lambda a: S.search_most(Eng(a.X, a.pred, a.selectors), a.max_depth)["spsf"],
}
runs = []
for rep in range(1, A.reps + 1):
    for name, a in inputs.items():
        line = []
        for meth, fn in METHODS.items():
            r, t = timed(lambda: fn(a))
            runs.append(dict(dataset=name, method=meth, engine=A.engine, rep=rep, result=r, time_s=t))
            line.append(f"{meth}={1000 * t:.1f}ms")
        print(time.strftime("%H:%M:%S"), f"rep {rep} {name:20s}", " ".join(line), flush=True)
C.write_csv(C.out("timing_runs.csv"), runs)
med = []
for name in inputs:
    for meth in METHODS:
        ts = [r["time_s"] for r in runs if r["dataset"] == name and r["method"] == meth]
        med.append(dict(dataset=name, method=meth, engine=A.engine, reps=len(ts), median_s=statistics.median(ts),
                        min_s=min(ts), max_s=max(ts)))
C.write_csv(C.out("timing.csv"), med)
