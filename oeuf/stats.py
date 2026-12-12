"""Significance and redundancy of unfair subgroups (Sect. 5 of the paper).

Significance: Pearson's chi-squared test on the 2x2 table (membership in d) x (prediction), which is equivalent to the
two-sided test comparing p_d with the positive rate of the complement of d. Bonferroni correction over m tests, where
m is the number of non-empty subgroups of depth at most delta.

Sample size (Corollary 1): if N >= N* = c_alpha / (16 gamma^2), every gamma-unfair subgroup is significant at level
alpha, where c_alpha is the critical value of the chi-squared distribution with one degree of freedom (with
Bonferroni: c_{alpha/m}).

Redundancy: a description is closed if no description with one more selector has the same extension. Unfair
descriptions that are not closed describe the same individuals as a longer unfair description.
"""
import math

import numpy as np


def z_two_sided(alpha):
    """z such that P(|Z| > z) = alpha for a standard normal Z (bisection on erfc). c_alpha = z^2."""
    lo, hi = 0.0, 40.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if math.erfc(mid / math.sqrt(2)) > alpha:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def n_star(gamma, alpha, m=1):
    """Sample size of Corollary 1, with a Bonferroni correction over m tests."""
    return z_two_sided(alpha / m) ** 2 / (16 * gamma ** 2)


def p_value(n, pos, N, P):
    """p-value of the chi-squared test of independence between membership in d (n individuals, pos positive
    predictions) and the prediction, among N individuals with P positive predictions. None if n == N."""
    if n == N:
        return None
    p0 = P / N
    z = (pos / n - (P - pos) / (N - n)) / math.sqrt(p0 * (1 - p0) * (1 / n + 1 / (N - n)))
    return math.erfc(abs(z) / math.sqrt(2))


def is_closed(B, path):
    """True if no refinement of the description `path` by one selector has the same extension. B: ProjData."""
    idx = np.arange(B.n_tuples)
    for j in path:
        idx = idx[B.Tcols[B.sel_attr[j]][idx] == B.sel_code[j]]
    used = {int(B.sel_attr[j]) for j in path}
    for a in range(len(B.attrs)):
        if a in used:
            continue
        col = B.Tcols[a][idx]
        if col[0] > 0 and (col == col[0]).all():   # every individual of d has the same selector value for a
            return False
    return True


def audit_statistics(B, unfair, m, alpha=0.05, gamma=0.005):
    """unfair: list of (path, n, pos, SPSF) from search_all; m: number of non-empty subgroups (Bonferroni).
    Returns the counts of Table 3 of the paper."""
    sig = sig_bonf = closed = 0
    for path, n, pos, _ in unfair:
        pv = p_value(n, pos, B.N, B.P)
        if pv is not None:
            sig += pv < alpha
            sig_bonf += pv < alpha / m
        closed += is_closed(B, path)
    k = len(unfair)
    return dict(N=B.N, n_star=math.ceil(n_star(gamma, alpha, m)), unfair=k, significant=sig, significant_bonferroni=sig_bonf,
                closed=closed, redundant_share=(1 - closed / k) if k else 0.0, m=m)
