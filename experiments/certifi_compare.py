"""Comparison of OEUF-Most with the exact branch-and-bound search of CertIFI (certifi-learn, Nemecek et al.).

CertIFI searches the same space as OEUF: conjunctions of protected selectors, at most one per attribute (one-hot
groups, no negations), up to the maximum depth. It returns one subgroup of maximum violation. We run it with the
SPSF measure (bound P(d) max(p0, 1 - p0)) and with the MSD measure, whose bound equals the optimistic estimate of
OEUF up to the factor p0 (1 - p0). Both runs must reach the optimum of OEUF-Most. CertIFI is single-threaded.
Times start from the loaded DataFrame and include building the inputs of each method; median of --reps runs.

Requires: pip install certifi-learn  (optional dependency, not in requirements.txt)
Outputs (in results/): certifi_runs.csv, certifi.csv.
Usage: python experiments/certifi_compare.py [--reps 5] [--datasets ...]
"""
import argparse
import statistics
import time

import _common as C
from oeuf import data, search as S

import _certifi as CF

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
C.datasets_arg(ap)
ap.add_argument("--reps", type=int, default=5)
A = ap.parse_args()
inputs = {n: data.load(n) for n in A.datasets.split(",")}


def run_certifi(a, measure):
    r = CF.run(a.X, a.pred, a.selectors, a.max_depth, measure)
    return dict(spsf=r["spsf"], reason=r["reason"], nodes=r["nodes"], depth=r["depth"])


def run_oeuf(a):
    r = S.search_most(S.ProjData(a.X, a.pred, a.selectors), a.max_depth)
    return dict(spsf=r["spsf"], reason="optimal", nodes=r["evaluated"], depth=len(r["best"][0]) if r["best"] else 0)


METHODS = {"oeuf_most": run_oeuf, "certifi_msd": lambda a: run_certifi(a, "msd"),
           "certifi_spsf": lambda a: run_certifi(a, "spsf")}
runs = []
for rep in range(1, A.reps + 1):
    for name, a in inputs.items():
        line = []
        for meth, fn in METHODS.items():
            t = time.perf_counter(); r = fn(a); dt = time.perf_counter() - t
            runs.append(dict(dataset=name, method=meth, rep=rep, time_s=dt, **r))
            line.append(f"{meth}={1000 * dt:.1f}ms")
        print(time.strftime("%H:%M:%S"), f"rep {rep} {name:20s}", " ".join(line), flush=True)
C.write_csv(C.out("certifi_runs.csv"), runs)
med = []
for name in inputs:
    ref = next(r["spsf"] for r in runs if r["dataset"] == name and r["method"] == "oeuf_most")
    for meth in METHODS:
        rs = [r for r in runs if r["dataset"] == name and r["method"] == meth]
        ts = [r["time_s"] for r in rs]
        med.append(dict(dataset=name, method=meth, reps=len(ts), median_s=statistics.median(ts), min_s=min(ts),
                        max_s=max(ts), spsf=rs[0]["spsf"], same_optimum=abs(rs[0]["spsf"] - ref) < 1e-12,
                        reason=rs[0]["reason"], nodes=rs[0]["nodes"], certifi_version=CF.VERSION))
C.write_csv(C.out("certifi.csv"), med)
for m in med:
    print(f"{m['dataset']:20s} {m['method']:13s} {1000 * m['median_s']:10.2f} ms  spsf={m['spsf']:.6f} "
          f"same={m['same_optimum']} {m['reason']} nodes={m['nodes']}")
