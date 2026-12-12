"""Shared helpers for the experiment scripts: one thread per process, output directory, CSV writing."""
import csv
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RESULTS = os.environ.get("OEUF_RESULTS") or os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)


def out(*parts):
    path = os.path.join(RESULTS, *parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def write_csv(path, rows, fields=None):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader(); w.writerows(rows)


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def datasets_arg(ap, default=None):
    from oeuf.data import DATASETS
    ap.add_argument("--datasets", default=default or ",".join(DATASETS), help="comma-separated list")
