"""Summary of the scaling experiment: Markdown tables (results/scaling/scaling.md) with, for each run file,
(1) OEUF-All vs the enumeration without pruning vs contingency tables, and (2) OEUF-Most vs MSD (proven optimality,
gap, same SPSF, MSD subgroup among the maximizers of OEUF-Most). '>' marks a run stopped by its budget or time limit.
Usage: python experiments/scaling_summary.py
"""
import glob
import os

import _common as C


def g(x):
    x = float(x)
    return f"{x:,.0f}" if x >= 100 else f"{x:.2f}" if x >= 0.1 else f"{x:.3f}"


def n(x):
    return f"{int(x):,}"


def conds(desc):
    return frozenset(c.replace(" ", "") for c in desc.split(" AND ") if c.strip())


ab = lambda r: r is not None and r["aborted"] == "True"
pre = lambda r: ">" if ab(r) else ""
md = []
for path in sorted(glob.glob(C.out("scaling", "*.csv"))):
    name = os.path.basename(path)[:-4]
    rs = C.read_csv(path)
    keys = sorted({(r["recode"], int(r["k"])) for r in rs},
                  key=lambda t: (-int(t[0].split(":")[1]) if t[0] else 0, t[1]))
    R = {(r["recode"], int(r["k"]), r["method"]): r for r in rs}
    if any(r["method"] == "oeuf_all" for r in rs):
        md += [f"### {name}: OEUF-All vs no pruning vs contingency tables (delta = k)", "",
               "| recode | k | added attributes | selectors | non-empty | evaluated (OEUF-All) | unfair | OEUF-All (s) | "
               "no pruning (s) | tables (s) | no pruning / OEUF | tables / OEUF |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for rc, k in keys:
            a, x, c = (R.get((rc, k, m)) for m in ("oeuf_all", "no_pruning", "count_tables"))
            if a is None:
                continue
            ratio = lambda r: (pre(r) + f"{float(r['time_s']) / float(a['time_s']):.1f}") if r else "–"
            md.append(f"| {rc or '–'} | {k} | {a['attrs_added'] or '–'} | {a['n_selectors']} | "
                      f"{(pre(c) + n(c['evaluated'])) if c else '–'} | {n(a['evaluated'])} | {n(a['unfair'])} | "
                      f"{g(a['time_s'])} | {(pre(x) + g(x['time_s'])) if x else '–'} | "
                      f"{(pre(c) + g(c['time_s'])) if c else '–'} | {ratio(x)} | {ratio(c)} |")
        md.append("")
    if any(r["method"] == "oeuf_most" for r in rs):
        md += [f"### {name}: OEUF-Most vs MSD", "",
               "| recode | k | selectors | SPSF* | maximizers | evaluated (OEUF-Most) | OEUF-Most (s) | MSD (s) | "
               "MSD proved optimality | MSD gap | same SPSF | MSD subgroup among maximizers | MSD / OEUF-Most |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for rc, k in keys:
            m, s = R.get((rc, k, "oeuf_most")), R.get((rc, k, "msd"))
            if m is None:
                continue
            head = (f"| {rc or '–'} | {k} | {m['n_selectors']} | {float(m['spsf']):.4f} | {m['n_maximizers']} | "
                    f"{n(m['evaluated'])} | {g(m['time_s'])} |")
            if s is None:
                md.append(head + " not run | | | | | |")
                continue
            proven = not ab(s)
            same = s["spsf"] not in ("", None) and abs(float(s["spsf"]) - float(m["spsf"])) < 1e-12
            inb = conds(s["note"].split(" ValueError")[0]) in [conds(b) for b in m["note"].split(" | ")]
            inb = "yes" if inb else ("? (> 4 maximizers)" if int(m["n_maximizers"]) > 4 else "other description")
            gap = "" if s["msd_gap"] in ("", None) else f"{100 * float(s['msd_gap']):.1f}%"
            md.append(head + f" {'' if proven else '>'}{g(s['time_s'])} | "
                      f"{'yes' if proven else 'no (' + (s['msd_termination'] or 'error') + ')'} | {gap} | "
                      f"{'yes' if same else 'no'} | {inb if same else '–'} | "
                      f"{'' if proven else '>'}{float(s['time_s']) / float(m['time_s']):,.0f} |")
        md.append("")
open(C.out("scaling", "scaling.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
