"""Optional check with Fairlearn (Sect. 6.2 of the paper): the number of unfair subgroups at every depth is computed
with Fairlearn's MetricFrame (selection rate of each description vs the whole population), on the same enumeration
without pruning, and compared with OEUF-All. Fairlearn evaluates one subgroup at a time and is very slow: from about
40 s (Bar Passage) to about 10 hours (ACS Employment) at the maximum depth. Use --budget to bound each depth.

Output: results/fairlearn.csv. Usage: python experiments/fairlearn_check.py [--datasets ...] [--budget 3600]
"""
import argparse
import time

import pandas as pd
from fairlearn.metrics import MetricFrame, selection_rate

import _common as C
from oeuf import data, search as S

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
C.datasets_arg(ap)
ap.add_argument("--budget", type=float, default=None, help="time budget per depth (s); default: none")
A = ap.parse_args()
rows = []
for name in A.datasets.split(","):
    a = data.load(name)
    X, pred = a.X, pd.Series(a.pred.to_numpy(), index=a.X.index)
    N, p0 = len(X), (pred == 1).sum() / len(X)
    B = S.ProjData(a.X, a.pred, a.selectors)
    for depth in range(1, a.max_depth + 1):
        t0 = time.time(); unfair = 0; aborted = False
        stack = [[s] for s in a.selectors]
        while stack:
            if A.budget is not None and time.time() - t0 > A.budget:
                aborted = True; break
            desc = stack.pop()
            mask = pd.Series(True, index=X.index)
            for attr, val in desc:
                mask &= X[attr] == val
            n = int(mask.sum())
            if n:
                mf = MetricFrame(metrics=selection_rate, y_true=a.y, y_pred=pred, sensitive_features=mask.astype(int))
                unfair += abs(mf.by_group[1] - p0) * (n / N) > S.GAMMA
            last = max(i for i, s in enumerate(a.selectors) if s == desc[-1])
            used = {x for x, _ in desc}
            if len(desc) < depth:
                stack += [desc + [s] for s in a.selectors[last + 1:] if s[0] not in used]
        t = time.time() - t0
        ref = S.search_all(B, depth, record=False)["unfair"]
        rows.append(dict(dataset=name, depth=depth, unfair_fairlearn=unfair, unfair_oeuf=ref, time_s=t,
                         aborted=aborted, same=(unfair == ref) if not aborted else ""))
        print(time.strftime("%H:%M:%S"), f"{name:20s} depth {depth}: Fairlearn {unfair} unfair in {t:.0f}s"
              f"{' (stopped by the budget)' if aborted else ''}, OEUF-All {ref}", flush=True)
        C.write_csv(C.out("fairlearn.csv"), rows)
        if aborted:
            break
