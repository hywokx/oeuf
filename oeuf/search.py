"""OEUF: exact search for unfair subgroups with optimistic estimates.

A description d is a conjunction of selectors (protected attribute = value), with at most one selector per attribute.
For a classifier with predictions y_hat on N individuals, with a share p0 of positive predictions,

    SPSF(d) = (n_d / N) |p_d - p0|                         (statistical parity subgroup fairness)
    oe(d)   = (n_d / N) max(p_d (1 - p0), (1 - p_d) p0)    (optimistic estimate: SPSF(d') <= oe(d) for d' refining d)

where n_d is the number of individuals described by d and p_d their share of positive predictions.
All comparisons are exact: they use the integer numerators N^2 SPSF(d) = |N pos(d) - n_d P| and
N^2 oe(d) = max(pos(d) (N - P), neg(d) P), where P is the number of positive predictions, and gamma as a fraction.

Searches (all share the same enumeration and differ only by their pruning):
  - search_all(prune=True)   OEUF-All: reports every description with SPSF > gamma; refines d only if oe(d) >= gamma.
  - search_all(prune=False)  the same enumeration without pruning (exhaustive baseline).
  - search_most              OEUF-Most: branch and bound; tau = best SPSF found so far (starting from 0); refines d
                             only if oe(d) >= tau; returns every description that reaches the optimum.

Enumeration: selectors are taken in the order of the selector list; a description is refined only with the selectors
that come after its last selector in this list and bear on an attribute it does not use yet, so that each description
is generated once. Empty descriptions are counted as evaluated but never refined (all their refinements are empty).
"Evaluated" = descriptions whose extension is computed, empty ones included.

Two interchangeable evaluation engines (same interface: expand / child):
  - BitsetData: one bitset (uint64 words) per selector and one for the positive predictions. The extension of a child
    is the AND of its parent's extension and of the bitset of the added selector; n_d and pos(d) are popcounts. All the
    children of a node are evaluated at once (vectorised AND and popcount).
  - ProjData: projection on the table of distinct tuples of protected-attribute values, each tuple weighted by its
    number of individuals and of positive predictions, as in subgroup discovery algorithms based on projected
    databases. A node keeps the indices of the tuples of its extension; the counts of all its children are obtained by
    one weighted bincount per candidate attribute. The state of a child is only computed if the child is refined.
    This is the engine used in the paper.
"""
import time
from fractions import Fraction

import numpy as np
import pandas as pd

GAMMA = 0.005


def pack(b):
    """bool[N] -> uint64[W] (bit i = row i)."""
    by = np.packbits(np.asarray(b, dtype=bool), bitorder="little")
    pad = (-len(by)) % 8
    if pad:
        by = np.concatenate([by, np.zeros(pad, np.uint8)])
    return by.view(np.uint64)


class _Selectors:
    """Selector list (in the given order), refinement rule and global statistics."""

    def _init_selectors(self, pred, selectors):
        y = np.asarray(pred) == 1
        self.y = y
        self.N = int(len(y)); self.P = int(y.sum()); self.p0 = self.P / self.N
        self.sens = [tuple(s) for s in selectors]
        self.attrs = list(dict.fromkeys(a for a, _ in self.sens))
        aidx = {a: i for i, a in enumerate(self.attrs)}
        self.sel_attr = np.array([aidx[a] for a, _ in self.sens], dtype=np.int64)
        self.sel_bit = (np.int64(1) << self.sel_attr).astype(np.int64)
        nsel = len(self.sens)
        self.after = [np.arange(j + 1, nsel, dtype=np.int64) for j in range(nsel)]
        self.root = np.arange(nsel, dtype=np.int64)

    def _codes(self, X):
        """Integer code of each row for each attribute: rank of its value among the selectors of the attribute, or -1
        if the value is not a selector. One factorisation per attribute."""
        self.vals = {a: [v for b, v in self.sens if b == a] for a in self.attrs}
        codes = {}
        for a in self.attrs:
            f, uniq = pd.factorize(X[a].to_numpy())
            pos = {u: i for i, u in enumerate(uniq)}
            lut = np.full(len(uniq) + 1, -1, dtype=np.int64)       # last cell: f == -1 (missing value)
            for c, v in enumerate(self.vals[a]):
                if v in pos:
                    lut[pos[v]] = c
            codes[a] = lut[f]
        code_of = {(a, v): c for a in self.attrs for c, v in enumerate(self.vals[a])}
        self.sel_code0 = np.array([code_of[x] for x in self.sens], dtype=np.int64)
        return codes

    def children(self, last, used):
        """Selectors that come after `last` in the list and bear on an attribute not used yet."""
        c = self.after[last]
        return c[(self.sel_bit[c] & used) == 0]

    def describe(self, path):
        """Human-readable description of a path of selector indices."""
        return " AND ".join(f"{a} = {v}" for a, v in (self.sens[j] for j in path))


class BitsetData(_Selectors):
    """Engine 1: one bitset per selector; extension of a child = AND with its parent's; counts = popcounts."""
    name = "bitset"

    def __init__(self, X, pred, selectors):
        self._init_selectors(pred, selectors)
        codes = self._codes(X)
        self.S = np.stack([pack(codes[a] == c) for (a, _), c in zip(self.sens, self.sel_code0.tolist())])
        self.Y = pack(self.y)

    def counts(self, M):
        n = np.bitwise_count(M).sum(axis=1, dtype=np.int64)
        pos = np.bitwise_count(M & self.Y).sum(axis=1, dtype=np.int64)
        return n, pos

    def expand(self, state, cand):
        M = self.S[cand] if state is None else (self.S[cand] & state)
        n, pos = self.counts(M)
        return n, pos, M

    def child(self, H, i):
        return H[i]


class ProjData(_Selectors):
    """Engine 2: projection on the table of distinct tuples (weighted by n and pos). State of a node = indices of
    the tuples of its extension."""
    name = "proj"

    def __init__(self, X, pred, selectors):
        self._init_selectors(pred, selectors)
        codes = self._codes(X); vals = self.vals
        C = np.stack([codes[a] for a in self.attrs], axis=1)
        T, inv = _distinct_rows(C, [len(vals[a]) + 1 for a in self.attrs])
        self.tn = np.bincount(inv, minlength=len(T)).astype(np.float64)
        self.tp = np.bincount(inv, weights=self.y.astype(np.float64), minlength=len(T))
        self.Tcols = [np.ascontiguousarray(T[:, j]) + 1 for j in range(len(self.attrs))]   # 0 = not a selector
        self.card = [len(vals[a]) + 1 for a in self.attrs]
        self.sel_code = self.sel_code0 + 1
        self.n_tuples = len(T)

    def expand(self, idx, cand):
        n = np.empty(len(cand), dtype=np.int64); pos = np.empty(len(cand), dtype=np.int64)
        ca = self.sel_attr[cand]
        w = self.tn if idx is None else self.tn[idx]
        wp = self.tp if idx is None else self.tp[idx]
        for a in np.unique(ca).tolist():
            col = self.Tcols[a] if idx is None else self.Tcols[a][idx]
            nb = np.bincount(col, weights=w, minlength=self.card[a])
            pb = np.bincount(col, weights=wp, minlength=self.card[a])
            m = ca == a
            codes = self.sel_code[cand[m]]
            n[m] = nb[codes]; pos[m] = pb[codes]
        return n, pos, (idx, cand)

    def child(self, H, i):
        idx, cand = H
        j = cand[i]; a = self.sel_attr[j]; c = self.sel_code[j]
        if idx is None:
            return np.flatnonzero(self.Tcols[a] == c)
        return idx[self.Tcols[a][idx] == c]


ENGINES = {"bitset": BitsetData, "proj": ProjData}


def _distinct_rows(C, card):
    """Distinct rows of C (codes >= -1) and index of each row; mixed-radix integer key when it fits in 62 bits."""
    radix = 1
    for c in card:
        radix *= c
    if radix < 2 ** 62:
        key = np.zeros(len(C), dtype=np.int64)
        for j, c in enumerate(card):
            key = key * c + (C[:, j] + 1)
        u, first, inv = np.unique(key, return_index=True, return_inverse=True)
        return C[first], inv.ravel()
    T, inv = np.unique(C, axis=0, return_inverse=True)
    return T, inv.ravel()


def _scores(n, pos, N, P):
    """Vectorised integer numerators of SPSF and of the optimistic estimate (both multiplied by N^2)."""
    n = np.asarray(n, dtype=np.int64); pos = np.asarray(pos, dtype=np.int64)
    return np.abs(N * pos - n * P), np.maximum(pos * (N - P), (n - pos) * P)


def gamma_fraction(gamma):
    """gamma as an exact fraction (num, den), e.g. 0.005 -> (1, 200)."""
    f = Fraction(str(gamma)) if isinstance(gamma, float) else Fraction(gamma)
    return f.numerator, f.denominator


def search_all(B, depth, gamma=GAMMA, prune=True, record=True, budget=None):
    """OEUF-All (prune=True), the same enumeration without pruning (prune=False), or with the minimum support of
    Sect. 4 only (prune="support": refine d only if (n_d / N) max(p0, 1 - p0) >= gamma, a weaker bound than oe).

    Returns dict(evaluated, nonempty, unfair, descs, max_spsf, aborted). descs (if record) lists the unfair
    descriptions as (path of selector indices, n_d, pos(d), SPSF). budget (seconds): stop early if exceeded
    (aborted=True, partial counts)."""
    N, P = B.N, B.P
    g_num, g_den = gamma_fraction(gamma)
    thr = g_num * N * N          # SPSF(d) > gamma  <=>  g_den * N^2 SPSF(d) > g_num * N^2
    deadline = None if budget is None else time.perf_counter() + budget
    aborted = False
    evaluated = nonempty = n_unfair = 0
    descs = [] if record else None
    best = -1.0
    stack = [(None, (), 0, -1)]
    while stack:
        if deadline is not None and time.perf_counter() > deadline:
            aborted = True; break
        mask, path, used, last = stack.pop()
        cand = B.root if mask is None else B.children(last, used)
        if len(cand) == 0:
            continue
        n, pos, H = B.expand(mask, cand)
        evaluated += len(cand)
        ne = n > 0
        nonempty += int(ne.sum())
        s, oe = _scores(n, pos, N, P)
        unf = ne & (g_den * s > thr)
        k = int(unf.sum())
        if k:
            n_unfair += k
            if record:
                for i in np.flatnonzero(unf):
                    descs.append((path + (int(cand[i]),), int(n[i]), int(pos[i]), int(s[i]) / (N * N)))
        if ne.any():
            best = max(best, int(np.max(s[ne])) / (N * N))
        if len(path) + 1 < depth:
            if prune == "support":
                exp = ne & (g_den * np.asarray(n, dtype=np.int64) * max(P, N - P) >= thr)
            else:
                exp = ne & (g_den * oe >= thr) if prune else ne
            for i in np.flatnonzero(exp):
                c = int(cand[i])
                stack.append((B.child(H, i), path + (c,), used | int(B.sel_bit[c]), c))
    return dict(evaluated=evaluated, nonempty=nonempty, unfair=n_unfair, descs=descs, max_spsf=best, aborted=aborted)


def search_most(B, depth):
    """OEUF-Most. Depth-first, last-in first-out; tau starts at 0; SPSF > tau replaces the current answer and
    SPSF == tau adds to it; a description is refined if oe >= tau. The counts of the children are computed when their
    parent is refined (they will all be popped); the decisions (tau, pruning) are taken when each child is popped.

    Returns dict(spsf, best (list of paths), evaluated, nonempty, expanded)."""
    N, P = B.N, B.P
    tau = 0; best = []           # tau = N^2 x best SPSF found so far (integer)
    evaluated = nonempty = expanded = 0
    n, pos, H = B.expand(None, B.root)
    # block = [cand, H, n, pos, path, used, r]  (r = number of elements left to pop, from the last to the first)
    stack = [[B.root.tolist(), H, n.tolist(), pos.tolist(), (), 0, len(B.root)]]
    while stack:
        b = stack[-1]
        if b[6] == 0:
            stack.pop(); continue
        b[6] -= 1; i = b[6]
        evaluated += 1
        nd = b[2][i]
        if nd == 0:
            continue
        nonempty += 1
        pd = b[3][i]
        s = abs(N * pd - nd * P)
        c = b[0][i]; desc = b[4] + (c,)
        if s > tau:
            best = [desc]; tau = s
        elif s == tau:
            best.append(desc)
        if max(pd * (N - P), (nd - pd) * P) >= tau and len(desc) < depth:
            used = b[5] | int(B.sel_bit[c])
            cand = B.children(c, used)
            if len(cand):
                expanded += 1
                n, pos, H = B.expand(B.child(b[1], i), cand)
                stack.append([cand.tolist(), H, n.tolist(), pos.tolist(), desc, used, len(cand)])
    return dict(spsf=tau / (N * N), best=best, evaluated=evaluated, nonempty=nonempty, expanded=expanded)


def desc_key(B, path):
    """Order-independent key of a description: frozenset of (attribute, value)."""
    return frozenset(B.sens[j] for j in path)


def oeuf(X, pred, selectors, depth, mode="all", gamma=GAMMA, engine="proj"):
    """Convenience entry point. mode="all": list of (description, n_d, pos(d), SPSF) of the gamma-unfair descriptions;
    mode="most": (maximum SPSF, list of the descriptions that reach it)."""
    B = ENGINES[engine](X, pred, selectors)
    if mode == "all":
        r = search_all(B, depth, gamma)
        return [(B.describe(p), n, pos, s) for p, n, pos, s in r["descs"]]
    r = search_most(B, depth)
    return r["spsf"], [B.describe(p) for p in r["best"]]
