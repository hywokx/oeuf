"""Baselines that enumerate the non-empty subgroups directly with contingency tables (no search tree)."""
import time
from itertools import combinations

import numpy as np

from .search import GAMMA, _Selectors


def _encode(X, pred, selectors):
    """Integer codes per attribute (in order of first appearance in the selector list); only the values that appear
    in the selector list are selectors (code -1 otherwise). Same factorisation as the search engines."""
    sel = _Selectors(); sel._init_selectors(pred, selectors)
    codes = sel._codes(X)
    C = np.stack([codes[a] for a in sel.attrs], axis=1)
    return sel.attrs, sel.vals, C, sel.y.astype(np.int64)


def count_table_numpy(X, pred, selectors, depth, gamma=GAMMA, budget=None):
    """Exhaustive enumeration of the non-empty subgroups of depth <= depth, by marginalising the table of distinct
    tuples on every subset of attributes (vectorised with NumPy). Returns dict(nonempty, unfair, max_spsf, aborted)."""
    attrs, vals, C, y = _encode(X, pred, selectors)
    N = len(y); p0 = int(y.sum()) / N
    T, inv = np.unique(C, axis=0, return_inverse=True)
    inv = inv.ravel()
    tn = np.bincount(inv, minlength=len(T)).astype(np.int64)
    tp = np.bincount(inv, weights=y, minlength=len(T)).astype(np.int64)
    card = [len(vals[a]) + 1 for a in attrs]          # +1: code -1 shifted to 0 (not a selector)
    k = len(attrs); nonempty = unfair = 0; best = -1.0
    deadline = None if budget is None else time.perf_counter() + budget
    for size in range(1, min(depth, k) + 1):
        for sub in combinations(range(k), size):
            if deadline is not None and time.perf_counter() > deadline:
                return dict(nonempty=nonempty, unfair=unfair, max_spsf=best, aborted=True)
            sub = list(sub)
            Ts = T[:, sub]
            keep = (Ts >= 0).all(axis=1)
            Ts = Ts[keep] + 1
            radix = 1
            for j in sub:
                radix *= card[j]
            if radix < 2 ** 62:
                key = np.zeros(len(Ts), dtype=np.int64)
                for col, j in enumerate(sub):
                    key = key * card[j] + Ts[:, col]
                u, inv2 = np.unique(key, return_inverse=True)
            else:
                u, inv2 = np.unique(Ts, axis=0, return_inverse=True)
            inv2 = inv2.ravel()
            n = np.bincount(inv2, weights=tn[keep], minlength=len(u))
            pos = np.bincount(inv2, weights=tp[keep], minlength=len(u))
            p = pos / n
            s = np.abs(p - p0) * (n / N)
            nonempty += len(u); unfair += int((s > gamma).sum())
            if len(u):
                best = max(best, float(s.max()))
    return dict(nonempty=nonempty, unfair=unfair, max_spsf=best, aborted=False)


def count_table_python(X, pred, selectors, depth, gamma=GAMMA):
    """Same enumeration in pure Python (dictionaries): table of distinct tuples, marginalised on every subset of at
    most `depth` attributes, then scan of all the non-empty subgroups."""
    sens = [tuple(s) for s in selectors]
    attrs = list(dict.fromkeys(a for a, _ in sens))
    ok = {a: {v for b, v in sens if b == a} for a in attrs}
    cols = [X[a].tolist() for a in attrs]
    ys = [int(v == 1) for v in np.asarray(pred).tolist()]
    full = {}
    for i, key in enumerate(zip(*cols)):
        c = full.get(key)
        if c is None:
            full[key] = [1, ys[i]]
        else:
            c[0] += 1; c[1] += ys[i]
    N = len(ys); P = sum(ys); p0 = P / N; k = len(attrs)
    cnt = {}
    for size in range(1, min(depth, k) + 1):
        for sub in combinations(range(k), size):
            d = {}
            for key, c in full.items():
                kk = tuple(key[i] for i in sub)
                if not all(kk[t] in ok[attrs[i]] for t, i in enumerate(sub)):
                    continue
                e = d.get(kk)
                if e is None:
                    d[kk] = [c[0], c[1]]
                else:
                    e[0] += c[0]; e[1] += c[1]
            cnt[sub] = d
    nonempty = unfair = 0; best = -1.0
    for sub, d in cnt.items():
        for key, (n, pp) in d.items():
            nonempty += 1
            q = abs(pp / n - p0) * (n / N)
            unfair += q > gamma
            best = max(best, q)
    return dict(nonempty=nonempty, unfair=unfair, max_spsf=best)


def count_table_descs(X, pred, selectors, depth, gamma=GAMMA):
    """Like count_table_python, but returns the unfair descriptions {frozenset((attribute, value)): SPSF} and the number
    of non-empty subgroups (used by the cross-checks)."""
    sens = [tuple(s) for s in selectors]
    attrs = list(dict.fromkeys(a for a, _ in sens))
    ok = {a: {v for b, v in sens if b == a} for a in attrs}
    cols = [X[a].tolist() for a in attrs]
    ys = [int(v == 1) for v in np.asarray(pred).tolist()]
    full = {}
    for i, key in enumerate(zip(*cols)):
        c = full.setdefault(key, [0, 0]); c[0] += 1; c[1] += ys[i]
    N = len(ys); p0 = sum(ys) / N; k = len(attrs); out = {}; nonempty = 0
    for size in range(1, min(depth, k) + 1):
        for sub in combinations(range(k), size):
            d = {}
            for key, c in full.items():
                kk = tuple(key[i] for i in sub)
                if all(kk[t] in ok[attrs[i]] for t, i in enumerate(sub)):
                    e = d.setdefault(kk, [0, 0]); e[0] += c[0]; e[1] += c[1]
            for kk, (n, pp) in d.items():
                nonempty += 1
                q = abs(pp / n - p0) * (n / N)
                if q > gamma:
                    out[frozenset((attrs[i], kk[t]) for t, i in enumerate(sub))] = q
    return out, nonempty
