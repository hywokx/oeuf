"""Deterministic results of the paper: search space, evaluated descriptions and unfair subgroups at every depth
(Fig. 1, Table 2), most unfair subgroups (Table 2) and their significance and redundancy (Table 3).

Outputs (in results/): counts_by_depth.csv, most_unfair.csv, table3_stats.csv, fig1/<dataset>.dat.
Usage: python experiments/counts.py [--datasets ...]
"""
import argparse
import time

import _common as C
from oeuf import baselines as BL, data, search as S, stats as ST

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
C.datasets_arg(ap)
A = ap.parse_args()
by_depth, most, table3 = [], [], []
for name in A.datasets.split(","):
    a = data.load(name)
    B = S.ProjData(a.X, a.pred, a.selectors)
    fig = ["depth space explored unfair"]
    space = 0
    for d in range(1, a.max_depth + 1):
        r = S.search_all(B, d, record=(d == a.max_depth))
        ct = BL.count_table_numpy(a.X, a.pred, a.selectors, d)
        by_depth.append(dict(dataset=name, depth=d, nonempty=ct["nonempty"], evaluated=r["evaluated"],
                             evaluated_nonempty=r["nonempty"], unfair=r["unfair"],
                             pruned_share=1 - r["nonempty"] / ct["nonempty"]))
        fig.append(f"{d} {ct['nonempty']} {r['nonempty']} {max(r['unfair'], 1)}")   # log scale: 0 drawn as 1
    open(C.out("fig1", f"{name}.dat"), "w").write("\n".join(fig) + "\n")
    m = S.search_most(B, a.max_depth)
    most.append(dict(dataset=name, depth=a.max_depth, spsf=repr(m["spsf"]), n_maximizers=len(m["best"]),
                     evaluated=m["evaluated"], evaluated_nonempty=m["nonempty"],
                     maximizers=" | ".join(B.describe(p) for p in m["best"])))
    st = ST.audit_statistics(B, r["descs"], m=ct["nonempty"])
    table3.append(dict(dataset=name, **st))
    print(time.strftime("%H:%M:%S"), f"{name:20s} unfair={r['unfair']} evaluated={r['nonempty']}/{ct['nonempty']} "
          f"SPSF*={m['spsf']:.4f} closed={st['closed']}", flush=True)
C.write_csv(C.out("counts_by_depth.csv"), by_depth)
C.write_csv(C.out("most_unfair.csv"), most)
C.write_csv(C.out("table3_stats.csv"), table3)
