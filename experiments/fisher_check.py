"""Robustness of Table 3 to small expected counts (reviewer question): two-sided Fisher exact test, instead of
Pearson's chi-squared test, on the 2x2 table (membership in d) x (prediction) of every unfair description at the
maximum depth, without and with the Bonferroni correction over the m non-empty descriptions.

Outputs (in results/): fisher.csv.
Usage: python experiments/fisher_check.py [--datasets ...]
"""
import argparse

from scipy.stats import fisher_exact

import _common as C
from oeuf import data, search as S, stats as ST

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
C.datasets_arg(ap)
ap.add_argument("--alpha", type=float, default=0.05)
A = ap.parse_args()
rows = []
for name in A.datasets.split(","):
    a = data.load(name)
    B = S.ProjData(a.X, a.pred, a.selectors)
    r = S.search_all(B, a.max_depth)
    N, P = B.N, B.P
    m = S.search_all(B, a.max_depth, prune=False, record=False)["nonempty"]     # all non-empty descriptions
    sig = sig_bonf = pearson = small = 0
    pmin = 1.0
    for _, n, pos, _ in r["descs"]:
        table = [[pos, n - pos], [P - pos, (N - n) - (P - pos)]]
        p = fisher_exact(table, alternative="two-sided").pvalue
        pmin = min(pmin, p)
        sig += int(p < A.alpha); sig_bonf += int(p < A.alpha / m)
        pearson += ST.p_value(n, pos, N, P) < A.alpha
        small += min(n * P, n * (N - P), (N - n) * P, (N - n) * (N - P)) < 5 * N    # an expected count below 5
    rows.append(dict(dataset=name, unfair=r["unfair"], m=m, pearson_significant=pearson, fisher_significant=sig,
                     fisher_significant_bonferroni=sig_bonf, min_fisher_p=float(pmin), expected_count_below_5=small))
    print(rows[-1], flush=True)
C.write_csv(C.out("fisher.csv"), rows)
