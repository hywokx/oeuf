"""Maximum Subgroup Discrepancy (MSD), the exact mixed-integer method of Nemecek et al. (KDD 2025), called through
its reference implementation (package humancompatible-detect) with the open-source solver HiGHS.

MSD maximises |P(S | y_hat = 1) - P(S | y_hat = 0)| over the subgroups S, with the two samples D_{y_hat=1} and
D_{y_hat=0}. Its optimum is a description of maximum SPSF (Proposition 2 of the paper: SPSF = MSD p0 (1 - p0)).

run_msd also records whether HiGHS proved optimality, its termination condition, its bounds and its gap. If HiGHS
stops at the time limit without proving optimality, the best solution found is still decoded (the library is told
that the rule is optimal, to avoid its ValueError), and the true status is returned.
"""
import contextlib
import io
import re
import time

import numpy as np
import pandas as pd

_INFO = {}
_installed = False


def _install():
    global _installed
    if _installed:
        return
    from humancompatible.detect.methods.msd import one_rule
    make_solver, find_rule = one_rule.OneRule._make_solver, one_rule.OneRule.find_rule

    def make_solver_rec(self, *a, **k):
        solver = make_solver(self, *a, **k); solve = solver.solve

        def solve_rec(*sa, **sk):
            t = time.time(); r = solve(*sa, **sk)
            _INFO["solve_time"] = time.time() - t; _INFO["result"] = r
            return r
        solver.solve = solve_rec
        return solver

    def find_rule_rec(self, *a, **k):
        rule, opt = find_rule(self, *a, **k); _INFO["optimal"] = opt
        return rule, (True if rule is not None else opt)

    one_rule.OneRule._make_solver, one_rule.OneRule.find_rule = make_solver_rec, find_rule_rec
    _installed = True


def _spsf(X, pred, subgroup):
    """SPSF of a subgroup given as 'A = v AND B = w' (values compared with their original types)."""
    m = np.ones(len(X), dtype=bool)
    for a, v in re.findall(r"(\w+)\s*=\s*(\S+)", subgroup):
        x = pd.to_numeric(v, errors="coerce")
        val = v if pd.isna(x) else (int(x) if x == int(x) else x)
        m &= (X[a] == val).to_numpy()
    y = np.asarray(pred) == 1
    return abs(y[m].mean() - y.mean()) * m.mean()


def run_msd(X, pred, attributes, time_limit, n_min=10, seed=42):
    """MSD on the protected attributes `attributes` of X (original types). Returns a dict with the subgroup, its SPSF,
    the wall-clock time, the optimality status and the solver information."""
    _install()
    import humancompatible.detect.detect_bias as db
    _INFO.clear(); err = ""; t0 = time.time(); group = spsf = ""
    pred = np.asarray(pred)
    Xs = X[attributes].reset_index(drop=True)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            rule = db.most_biased_subgroup_two_samples(
                Xs[pred == 1].reset_index(drop=True), Xs[pred == 0].reset_index(drop=True),
                protected_list=attributes, continuous_list=[], fp_map=None, seed=seed, n_samples=1000000,
                method="MSD", verbose=0, method_kwargs={"time_limit": time_limit, "n_min": n_min, "solver": "highs"})
        group = " AND ".join(str(b) for _, b in rule)
        elapsed = time.time() - t0
        spsf = _spsf(X, pred, group)
    except Exception as e:  # noqa: BLE001 -- report any solver failure in the results
        elapsed, err = time.time() - t0, repr(e)[:200]
    r = _INFO.get("result"); term = lb = ub = gap = ""
    if r is not None:
        term = str(r.solver.termination_condition)
        try:
            lb, ub = float(r.problem.lower_bound), float(r.problem.upper_bound)
            gap = (ub - lb) / abs(ub) if ub not in (0.0, float("inf")) and ub == ub and lb == lb else ""
        except Exception:  # noqa: BLE001
            pass
    return dict(group=group, spsf=spsf, time=elapsed, optimal=_INFO.get("optimal"), termination=term, obj_lb=lb,
                obj_ub=ub, gap=gap, solve_time=_INFO.get("solve_time", ""), error=err)
