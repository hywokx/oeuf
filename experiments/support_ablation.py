"""Ablation of the optimistic estimate (reviewer question): OEUF-All against the same enumeration pruned only by the
minimum support of Sect. 4, (n_d / N) max(p0, 1 - p0) >= gamma, which is also the SPSF bound of CertIFI, and against
the exhaustive enumeration. All three return the same unfair subgroups; we report the non-empty descriptions evaluated
and the running time (median of --reps runs) at the maximum depth.

Outputs (in results/): support_ablation.csv.
Usage: python experiments/support_ablation.py [--reps 5] [--datasets ...]
"""
import argparse
import statistics
import time

import _common as C
from oeuf import data, search as S

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
C.datasets_arg(ap)
ap.add_argument("--reps", type=int, default=5)
A = ap.parse_args()
rows = []
for name in A.datasets.split(","):
    a = data.load(name)
    for meth, prune in (("exhaustive", False), ("support_only", "support"), ("oeuf_all", True)):
        ts = []
        for _ in range(A.reps):
            t = time.perf_counter()
            r = S.search_all(S.ProjData(a.X, a.pred, a.selectors), a.max_depth, prune=prune, record=False)
            ts.append(time.perf_counter() - t)
        rows.append(dict(dataset=name, method=meth, evaluated=r["evaluated"], evaluated_nonempty=r["nonempty"],
                         unfair=r["unfair"], median_s=statistics.median(ts), reps=A.reps))
        print(f"{name:20s} {meth:13s} nonempty={r['nonempty']:8d} unfair={r['unfair']:7d} "
              f"t={1000 * statistics.median(ts):.1f}ms", flush=True)
    assert len({r["unfair"] for r in rows[-3:]}) == 1, "the three enumerations must find the same unfair subgroups"
C.write_csv(C.out("support_ablation.csv"), rows)
