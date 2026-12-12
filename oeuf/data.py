"""Audit inputs of the paper (built by scripts/download_data.py)."""
import json
import os
from dataclasses import dataclass

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUDIT = os.path.join(ROOT, "data", "audit")
DATASETS = ["student", "bar_pass", "adult", "acs_travel_time", "acs_mobility", "acs_income", "acs_public_coverage",
            "acs_employment"]
NAMES = dict(student="Student", bar_pass="Bar Passage", adult="Adult", acs_travel_time="ACS Travel Time",
             acs_mobility="ACS Mobility", acs_income="ACS Income", acs_public_coverage="ACS Public Cov.",
             acs_employment="ACS Employment")


@dataclass
class AuditInput:
    name: str
    selectors: list          # [(attribute, value)], values as strings, in the order used by the search
    attributes: list         # protected attributes
    X: pd.DataFrame          # all test features, as strings (selector values are compared as strings)
    raw: pd.DataFrame        # the same features with their original types (used by MSD)
    y: pd.Series             # true labels
    pred: pd.Series          # predictions of the classifier (1 = positive)
    max_depth: int           # number of protected attributes


def load(name):
    path = os.path.join(AUDIT, f"{name}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: run python scripts/download_data.py first")
    df = pd.read_csv(path)
    meta = json.load(open(os.path.join(AUDIT, f"{name}.json")))
    raw = df.drop(columns=["predictions", "y_test"])
    X = raw.astype(str)
    return AuditInput(name, [tuple(s) for s in meta["selectors"]], meta["protected_attributes"], X, raw,
                      df["y_test"], df["predictions"], meta["max_depth"])
