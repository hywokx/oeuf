"""Call of the exact branch-and-bound search of CertIFI (certifi-learn, Nemecek et al.) on the search space of OEUF.

CertIFI receives one binary column per selector of OEUF and one one-hot group per attribute, without negations, so
that it searches the same conjunctions (at most one selector per attribute) up to the same depth. It returns one
subgroup of maximum violation. With measure="msd", its bound max(P_D+(d), P_D-(d)) equals the optimistic estimate
of OEUF divided by p0 (1 - p0); with measure="spsf", its bound is P(d) max(p0, 1 - p0). CertIFI is single-threaded.
Optional dependency: pip install certifi-learn
"""
import numpy as np

import certifi_learn
from certifi_learn import exact as CE
from certifi_learn.exact import _common as CEC

VERSION = certifi_learn.__version__
_NODES = {}
_core = CEC._core


class _Core:
    """Wrapper of the Rust core that records the number of visited nodes, which the public API discards."""

    def __getattr__(self, name):
        return getattr(_core, name)

    @staticmethod
    def search(*args, **kw):
        r = _core.search(*args, **kw)
        _NODES["last"] = r[2]
        return r


CEC._core = _Core()


def inputs(X, selectors):
    cols, groups = [], {}
    for j, (att, val) in enumerate(selectors):
        cols.append((X[att].to_numpy() == val).astype(np.uint8))
        groups.setdefault(att, []).append(j)
    return np.column_stack(cols), list(groups.values())


def run(X, pred, selectors, depth, measure="msd", time_limit=None):
    """Most violating subgroup; returns its SPSF (the MSD value is rescaled by p0 (1 - p0))."""
    P, groups = inputs(X, selectors)
    yhat = np.asarray(pred, dtype=float)
    fn = CE.msd if measure == "msd" else CE.spsf
    sg = fn(P, yhat, groups=groups, max_depth=depth, time_limit=time_limit)
    p0 = yhat.mean()
    spsf = sg.violation * p0 * (1 - p0) if measure == "msd" else sg.violation
    return dict(spsf=float(spsf), reason=sg.reason, nodes=_NODES.get("last"), depth=len(sg.literals),
                literals=[selectors[i] if isinstance(i, (int, np.integer)) else i for i in sg.literals])
