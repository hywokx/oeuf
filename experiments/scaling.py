"""Scaling experiment (Sect. 6.4 of the paper): larger search spaces built from real data.

Non-protected attributes of the individuals (marital status, education, ...) are added one at a time to the protected
attributes of an ACS dataset, with delta = k (the number of attributes), as in subgroup discovery where any attribute
can describe a subgroup. With --recode ATTR:q, a protected attribute is replaced by ATTR // q instead (number of
values of the place of birth on ACS Income). Methods: OEUF-All, the same enumeration without pruning, NumPy contingency
tables (each with a time budget), OEUF-Most and MSD (HiGHS, with a time limit). Each configuration is run once.
With --msd-stop, MSD is not run again for larger k once it has failed to prove optimality.

Output: results/scaling/<dataset><tag>.csv (one row per run, appended).
Usage: see run_all.sh.
"""
import argparse
import csv
import os
import time

import pandas as pd

import _common as C
from oeuf import baselines as BL, data, search as S

COLS = ["dataset", "k", "attrs_added", "n_selectors", "depth", "method", "evaluated", "evaluated_nonempty", "unfair",
        "spsf", "n_maximizers", "time_s", "aborted", "budget_s", "note", "msd_optimal", "msd_termination", "msd_obj_lb",
        "msd_obj_ub", "msd_gap", "msd_solve_s", "msd_limit_s", "recode"]


def schl6(v):
    """Educational attainment in 6 levels."""
    v = int(v)
    return "NA" if v == 0 else "lt_HS" if v <= 15 else "HS" if v <= 17 else "college" if v <= 20 else \
        "bachelor" if v == 21 else "graduate"


def extra_column(raw, name):
    if name == "SCHL6":
        return raw["SCHL"].map(schl6).astype(str)
    if name == "OCCP10":
        return (raw["OCCP"].astype(int) // 1000).astype(str)
    return raw[name].astype(str)


def build(name, extras, recode=""):
    """Selectors of the protected attributes, then (in run order) the selectors of the added attributes.
    X: values as strings (search); Xm: original types (MSD)."""
    a = data.load(name)
    sel, X, Xm = list(a.selectors), a.X.copy(), a.raw.copy()
    if recode:
        attr, q = recode.split(":"); q = int(q)
        Xm[attr] = Xm[attr].astype(int) // q
        new = [(attr, v) for v in sorted(Xm[attr].astype(str).unique(), key=lambda z: (len(z), z))]
        i0 = min(i for i, x in enumerate(sel) if x[0] == attr)
        sel = [x for x in sel[:i0] if x[0] != attr] + new + [x for x in sel[i0:] if x[0] != attr]
        X[attr] = Xm[attr].astype(str).to_numpy()
    added = []
    for e in extras:
        col = extra_column(a.raw, e)
        X[e] = col.to_numpy()
        Xm[e] = col.to_numpy() if e == "SCHL6" else pd.to_numeric(col).to_numpy()
        added += [(e, v) for v in sorted(X[e].unique(), key=lambda z: (len(z), z))]
    return a, sel, X, Xm, added


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--extras", default="", help="attributes to add, in order (comma-separated)")
    ap.add_argument("--ks", default="", help="values of k to run (default: all)")
    ap.add_argument("--methods", default="oeuf_all,no_pruning,count_tables,oeuf_most,msd")
    ap.add_argument("--budget", type=float, default=300, help="time budget (s) of the enumerations and CertIFI")
    ap.add_argument("--msd-limit", type=int, default=1800, help="time limit (s) of MSD")
    ap.add_argument("--msd-stop", action="store_true")
    ap.add_argument("--recode", default="", help="ATTR:q replaces the protected attribute ATTR by ATTR // q")
    ap.add_argument("--tag", default="")
    A = ap.parse_args()
    extras = [e for e in A.extras.split(",") if e]
    a, sel0, X, Xm, added = build(A.dataset, extras, A.recode)
    k0 = len(a.attributes)
    ks = [int(k) for k in A.ks.split(",")] if A.ks else list(range(k0, k0 + len(extras) + 1))
    meths = A.methods.split(",")
    path = C.out("scaling", f"{A.dataset}{A.tag}.csv")
    if not os.path.exists(path):
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow(COLS)
    if "msd" in meths:
        from oeuf.msd import run_msd
    if any(m.startswith("certifi") for m in meths):
        import _certifi as CF
    msd_failed, dead = False, set()     # enumerations over budget are not run again for a larger k
    for k in ks:
        add = extras[:k - k0]
        sel = [x for x in added if x[0] in add][::-1] + sel0     # added selectors first, in reverse order
        attrs = a.attributes + add
        Xk = X[attrs]

        def emit(**r):
            row = dict(dataset=A.dataset, k=k, attrs_added="+".join(add), n_selectors=len(sel), depth=k,
                       budget_s=A.budget, recode=A.recode, **r)
            if r["method"] in ("oeuf_all", "no_pruning", "count_tables") and r.get("aborted"):
                dead.add(r["method"])
            with open(path, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=COLS).writerow(row)
            print(time.strftime("%H:%M:%S"), f"k={k} {r['method']:12s} evaluated={r.get('evaluated')} "
                  f"unfair={r.get('unfair')} spsf={r.get('spsf', '')} t={r['time_s']:.2f}s aborted={r.get('aborted')}",
                  flush=True)

        for meth in meths:
            if meth in dead:
                continue
            t = time.perf_counter()
            if meth in ("oeuf_all", "no_pruning"):
                r = S.search_all(S.ProjData(Xk, a.pred, sel), k, prune=(meth == "oeuf_all"), record=False,
                                 budget=A.budget)
                emit(method=meth, evaluated=r["evaluated"], evaluated_nonempty=r["nonempty"], unfair=r["unfair"],
                     spsf=repr(r["max_spsf"]), time_s=time.perf_counter() - t, aborted=r["aborted"])
            elif meth == "count_tables":
                r = BL.count_table_numpy(Xk, a.pred, sel, k, budget=A.budget)
                emit(method=meth, evaluated=r["nonempty"], evaluated_nonempty=r["nonempty"], unfair=r["unfair"],
                     spsf=repr(r["max_spsf"]), time_s=time.perf_counter() - t, aborted=r["aborted"])
            elif meth == "oeuf_most":
                B = S.ProjData(Xk, a.pred, sel); r = S.search_most(B, k)
                emit(method=meth, evaluated=r["evaluated"], evaluated_nonempty=r["nonempty"], spsf=repr(r["spsf"]),
                     n_maximizers=len(r["best"]), time_s=time.perf_counter() - t, aborted=False,
                     note=" | ".join(B.describe(p) for p in r["best"][:4]))
            elif meth in ("certifi_msd", "certifi_spsf"):
                r = CF.run(Xk, a.pred, sel, k, meth.split("_")[1], time_limit=A.budget)
                emit(method=meth, evaluated=r["nodes"], spsf=repr(r["spsf"]), time_s=time.perf_counter() - t,
                     aborted=r["reason"] != "optimal", note=f"certifi {CF.VERSION} " + " AND ".join(
                         f"{x[0]} = {x[1]}" if isinstance(x, tuple) else str(x) for x in r["literals"]))
            elif meth == "msd" and not msd_failed:
                r = run_msd(Xm, a.pred, attrs, A.msd_limit)
                proven = bool(r["optimal"]) and not r["error"]
                msd_failed = (not proven) if A.msd_stop else False
                emit(method="msd", spsf=r["spsf"], time_s=r["time"], aborted=not proven,
                     note=r["group"] + (" " + r["error"] if r["error"] else ""), msd_optimal=r["optimal"],
                     msd_termination=r["termination"], msd_obj_lb=r["obj_lb"], msd_obj_ub=r["obj_ub"],
                     msd_gap=r["gap"], msd_solve_s=r["solve_time"], msd_limit_s=A.msd_limit)


if __name__ == "__main__":
    main()
