"""Table 2 of the paper (LaTeX rows and Markdown), from counts.py, timing.py and msd_timing.py.
Rows are sorted by number of individuals, as in the paper. In each block, the fastest time is in bold.
Outputs (in results/): table2.tex, table2.md.
Usage: python experiments/tables.py
"""
import os
import statistics

import _common as C
from oeuf.data import NAMES

ORDER = ["student", "bar_pass", "adult", "acs_mobility", "acs_public_coverage", "acs_travel_time", "acs_income",
         "acs_employment"]
counts = C.read_csv(C.out("counts_by_depth.csv"))
most = {r["dataset"]: r for r in C.read_csv(C.out("most_unfair.csv"))}
timing = {(r["dataset"], r["method"]): float(r["median_s"]) for r in C.read_csv(C.out("timing.csv"))}
msd = {}
if os.path.exists(C.out("msd_runs.csv")):
    for r in C.read_csv(C.out("msd_runs.csv")):
        if r["group"] and r["optimal"] == "True":
            msd.setdefault(r["dataset"], []).append(float(r["time"]))


def ms(x):
    return f"{x:.1f}" if x < 10 else f"{x:.0f}"


def sec(x):
    return f"{x:,.0f}" if x >= 1000 else f"{x:.1f}"


def bold(vals):
    m = min(v for v in vals if v is not None)
    return [None if v is None else (rf"\textbf{{{ms(1000 * v)}}}" if v == m else ms(1000 * v)) for v in vals]


tex, md = [], ["| Dataset | δ | Unfair | Eval. | Pruned | OEUF (ms) | No pruning (ms) | Tables (ms) | SPSF* | "
               "OEUF-Most (ms) | MSD (s) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for d in ORDER:
    if d not in most or (d, "oeuf_all") not in timing:
        continue
    c = max((r for r in counts if r["dataset"] == d), key=lambda r: int(r["depth"]))
    t = [timing[(d, m)] for m in ("oeuf_all", "no_pruning", "count_tables")]
    tm = timing[(d, "oeuf_most")]
    m = statistics.median(msd[d]) if d in msd else None
    most_cells = [ms(1000 * tm), sec(m) if m is not None else "--"]
    if m is not None:     # bold the faster of OEUF-Most and MSD
        i = 0 if tm <= m else 1
        most_cells[i] = rf"\textbf{{{most_cells[i]}}}"
    cells = [NAMES[d], c["depth"], f"{int(c['unfair']):,}", f"{int(c['evaluated_nonempty']):,}",
             f"{100 * float(c['pruned_share']):.1f}\\%"] + bold(t) + [f"{float(most[d]['spsf']):.4f}"] + most_cells
    tex.append(" & ".join(cells) + r"\\")
    md.append("| " + " | ".join(x.replace(r"\textbf{", "**").replace("}", "**").replace("\\%", "%") for x in cells) + " |")
open(C.out("table2.tex"), "w").write("\n".join(tex) + "\n")
open(C.out("table2.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
