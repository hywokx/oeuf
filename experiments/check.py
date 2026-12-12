"""Cross-checks between independent methods, at every depth and on every dataset:
  1. OEUF-All finds exactly the same unfair descriptions, with the same SPSF (up to 1e-12), as the enumeration of all
     the non-empty subgroups by contingency tables (pure Python implementation);
  2. the enumeration without pruning, the NumPy contingency tables and the pure Python contingency tables agree on the
     number of non-empty subgroups, of unfair subgroups and on the maximum SPSF;
  3. the two engines (bitset and projection) give the same counts for OEUF-All and OEUF-Most;
  4. OEUF-Most returns exactly the descriptions of maximum SPSF found by the exhaustive enumeration;
  5. the number of non-empty subgroups at the maximum depth is the one of Table 1 of the paper;
  6. if results/msd_runs.csv exists: every MSD run that proved optimality reaches the SPSF of OEUF-Most (up to 1e-12)
     and returns one of its maximizers.
Output: results/checks.csv. The exit status is 1 if a check fails.
Usage: python experiments/check.py [--datasets ...] [--max-depth-only]
"""
import argparse
import os
import sys

import _common as C
from oeuf import baselines as BL, data, search as S

TABLE1_NONEMPTY = dict(student=15774, bar_pass=2109, adult=20473, acs_travel_time=3061, acs_mobility=41183,
                       acs_income=11740, acs_public_coverage=84461, acs_employment=141184)
ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
C.datasets_arg(ap)
ap.add_argument("--max-depth-only", action="store_true", help="check only the maximum depth (faster)")
A = ap.parse_args()
rows = []


def check(name, what, ok, detail=""):
    rows.append(dict(dataset=name, check=what, ok=bool(ok), detail=detail))
    print(f"{'OK  ' if ok else 'FAIL'} {name:20s} {what} {detail}", flush=True)


def conds(s):
    return frozenset(c.strip().replace(" ", "") for c in s.split(" AND "))


msd = C.read_csv(C.out("msd_runs.csv")) if os.path.exists(C.out("msd_runs.csv")) else []
for name in A.datasets.split(","):
    a = data.load(name)
    P, Bb = S.ProjData(a.X, a.pred, a.selectors), S.BitsetData(a.X, a.pred, a.selectors)
    depths = [a.max_depth] if A.max_depth_only else range(1, a.max_depth + 1)
    for d in depths:
        ref, nonempty = BL.count_table_descs(a.X, a.pred, a.selectors, d)
        r = S.search_all(P, d)
        got = {S.desc_key(P, p): s for p, _, _, s in r["descs"]}
        same = got.keys() == ref.keys() and all(abs(got[k] - ref[k]) <= 1e-12 for k in ref)
        check(name, f"depth {d}: OEUF-All = contingency tables (same unfair descriptions and SPSF)", same,
              f"{len(got)} vs {len(ref)}")
        x = S.search_all(P, d, prune=False, record=False)
        ctn = BL.count_table_numpy(a.X, a.pred, a.selectors, d)
        ctp = BL.count_table_python(a.X, a.pred, a.selectors, d)
        check(name, f"depth {d}: no pruning = NumPy tables = Python tables (non-empty, unfair, max SPSF)",
              x["nonempty"] == ctn["nonempty"] == ctp["nonempty"] == nonempty
              and x["unfair"] == ctn["unfair"] == ctp["unfair"] == len(ref)
              and abs(x["max_spsf"] - ctn["max_spsf"]) <= 1e-12 and abs(x["max_spsf"] - ctp["max_spsf"]) <= 1e-12,
              f"{x['nonempty']} non-empty, {x['unfair']} unfair")
        rb = S.search_all(Bb, d, record=False)
        mp, mb = S.search_most(P, d), S.search_most(Bb, d)
        check(name, f"depth {d}: bitset engine = projection engine (OEUF-All and OEUF-Most)",
              (rb["evaluated"], rb["unfair"]) == (r["evaluated"], r["unfair"])
              and (mb["spsf"], mb["best"], mb["evaluated"]) == (mp["spsf"], mp["best"], mp["evaluated"]))
        allx = S.search_all(P, d, prune=False, gamma=-1.0)          # every non-empty description, with its SPSF
        top = {S.desc_key(P, p) for p, _, _, s in allx["descs"] if s == x["max_spsf"]}
        check(name, f"depth {d}: OEUF-Most = maximizers of the exhaustive enumeration",
              mp["spsf"] == x["max_spsf"] and {S.desc_key(P, p) for p in mp["best"]} == top,
              f"SPSF* = {mp['spsf']:.6f}, {len(top)} maximizer(s)")
    check(name, "non-empty subgroups at the maximum depth = Table 1", nonempty == TABLE1_NONEMPTY.get(name, nonempty),
          str(nonempty))
    best = {conds(P.describe(p)) for p in mp["best"]}
    for m in (m for m in msd if m["dataset"] == name and m["optimal"] == "True" and not m["error"]):
        check(name, f"MSD run {m['rep']}: same SPSF as OEUF-Most and subgroup among its maximizers",
              abs(float(m["spsf"]) - mp["spsf"]) <= 1e-12 and conds(m["group"]) in best, m["group"])
C.write_csv(C.out("checks.csv"), rows)
bad = sum(not r["ok"] for r in rows)
print(f"{len(rows) - bad} / {len(rows)} checks passed")
sys.exit(1 if bad else 0)
