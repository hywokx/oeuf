"""Download the raw datasets and build the audit inputs used in the paper.

For each dataset, this script rebuilds the test set on which the classifier was evaluated (same preprocessing and
same train/test split as the original training scripts), checks it against a SHA-256 fingerprint, and joins it with
the predictions shipped in data/predictions/. The result is written to data/audit/<dataset>.csv, next to the list of
selectors (protected attribute = value) in data/audit/<dataset>.json.

Sources:
  - Student Performance and Adult: UCI Machine Learning Repository (CC BY 4.0), downloaded automatically.
  - ACS Employment, Income, Mobility, Public Coverage and Travel Time: US Census ACS PUMS, California, 2018, 1-year,
    downloaded automatically with the folktables package.
  - Bar Passage: Kaggle. Kaggle requires an account, so this file must be downloaded by hand: place
    bar_pass_prediction.csv in data/raw/ before running this script.

Usage: python scripts/download_data.py [--datasets student,adult,...] [--force]
"""
import argparse
import hashlib
import io
import json
import os
import sys
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
PRED = os.path.join(ROOT, "data", "predictions")
AUDIT = os.path.join(ROOT, "data", "audit")

UCI_STUDENT = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
UCI_ADULT = "https://archive.ics.uci.edu/static/public/2/adult.zip"
DATASETS = ["student", "bar_pass", "adult", "acs_travel_time", "acs_mobility", "acs_income", "acs_public_coverage",
            "acs_employment"]


def fetch(url, name):
    """Download url to data/raw/name (once) and return the local path."""
    os.makedirs(RAW, exist_ok=True)
    path = os.path.join(RAW, name)
    if not os.path.exists(path):
        print(f"  downloading {url}", flush=True)
        with urllib.request.urlopen(url) as r, open(path + ".part", "wb") as f:
            f.write(r.read())
        os.replace(path + ".part", path)
    return path


def decode(col, categories):
    """Replace ordinal codes 0, 1, ... by the original category names."""
    return col.replace({i: v for i, v in enumerate(categories)})


# ------------------------------------------------------------------------------------------- test sets
def student():
    with zipfile.ZipFile(fetch(UCI_STUDENT, "student+performance.zip")) as outer:
        with zipfile.ZipFile(io.BytesIO(outer.read("student.zip"))) as inner:
            d = pd.read_csv(inner.open("student-mat.csv"), sep=";")
    d["G3"] = d["G3"].apply(lambda x: "pass" if x >= 10 else "fail")
    cats = ["school", "sex", "address", "famsize", "Pstatus", "Mjob", "Fjob", "reason", "guardian", "schoolsup",
            "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic", "G3"]
    enc = OrdinalEncoder()
    d[cats] = enc.fit_transform(d[cats])
    X, y = d.drop(columns=["G3"]), d["G3"]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.4, random_state=42)
    for a, i in (("sex", 1), ("school", 0), ("address", 2), ("Mjob", 5), ("Fjob", 6)):
        X_test[a] = decode(X_test[a], enc.categories_[i])
    return X_test, y_test


def adult():
    cols = ["age", "workclass", "fnlwgt", "education", "education_num", "marital_status", "occupation",
            "relationship", "race", "sex", "capital_gain", "capital_loss", "hours_per_week", "native_country", "income"]
    with zipfile.ZipFile(fetch(UCI_ADULT, "adult.zip")) as z:
        train = pd.read_csv(z.open("adult.data"), sep=", ", comment="|", header=None, engine="python")
        test = pd.read_csv(z.open("adult.test"), sep=", ", comment="|", header=None, engine="python")
    train.columns = cols; test.columns = cols
    test["income"] = test["income"].str.rstrip(".")
    cats = ["workclass", "education", "marital_status", "occupation", "relationship", "race", "sex",
            "native_country", "income"]
    enc = OrdinalEncoder().fit(pd.concat([train[cats], test[cats]]))
    test[cats] = enc.transform(test[cats])
    X_test, y_test = test.drop(columns=["income"]), test["income"]
    for a, i in (("marital_status", 2), ("relationship", 4), ("race", 5), ("sex", 6), ("native_country", 7)):
        X_test[a] = decode(X_test[a], enc.categories_[i])
    X_test["age"] = X_test["age"] // 10          # age in decades, as AGEP in the ACS datasets
    return X_test, y_test


def bar_pass():
    path = os.path.join(RAW, "bar_pass_prediction.csv")
    if not os.path.exists(path):
        sys.exit("Bar Passage: download bar_pass_prediction.csv from Kaggle and place it in data/raw/ "
                 "(see README.md).")
    d = pd.read_csv(path)
    drop = ["ID", "ugpa", "zgpa", "zfygpa", "cluster", "bar1", "bar1_yr", "bar2", "bar2_yr", "bar_passed", "race",
            "race2", "black", "asian", "hisp", "Dropout", "parttime", "age", "index6040", "indxgrp", "indxgrp2",
            "dnn_bar_pass_prediction", "male", "pass_bar", "other", "sex"]
    d = d.drop(columns=drop).dropna()
    d["bar"] = np.where(d["bar"] == "c Failed", "failed", "passed")
    cats = ["grad", "gender", "race1", "bar"]
    enc = OrdinalEncoder()
    d[cats] = enc.fit_transform(d[cats])
    X, y = d.drop(columns=["bar"]), d["bar"]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.4, stratify=y, random_state=42)
    X_test = X_test.copy()
    X_test["grad"] = X_test["grad"].replace({0: enc.categories_[0][0]})
    X_test["gender"] = decode(X_test["gender"], enc.categories_[1])
    X_test["race1"] = decode(X_test["race1"], enc.categories_[2])
    return X_test, y_test


ACS = {  # task, target, columns divided by 10, columns divided by 10,000 (personal income)
    "acs_employment": ("ACSEmployment", "ESR", ["AGEP"], []),
    "acs_income": ("ACSIncome", "PINCP", ["AGEP", "WKHP"], []),
    "acs_mobility": ("ACSMobility", "MIG", ["AGEP", "WKHP", "JWMNP"], ["PINCP"]),
    "acs_public_coverage": ("ACSPublicCoverage", "PUBCOV", ["AGEP"], ["PINCP"]),
    "acs_travel_time": ("ACSTravelTime", "JWMNP", ["AGEP", "POVPIP"], []),
}
_acs_raw = None


def acs(name):
    global _acs_raw
    import folktables
    task, target, by10, by10k = ACS[name]
    if _acs_raw is None:
        src = folktables.ACSDataSource(survey_year="2018", horizon="1-Year", survey="person",
                                       root_dir=os.path.join(RAW, "acs"))
        _acs_raw = src.get_data(states=["CA"], download=True)
    feats, labels, _ = getattr(folktables, task).df_to_pandas(_acs_raw)
    d = pd.concat([feats, labels], axis=1)
    # the original pipeline went through a CSV file: reproduce its dtypes before the integer conversion
    d = pd.read_csv(io.StringIO(d.to_csv(index=False)))
    for c in by10:
        d[c] = d[c] / 10
    for c in by10k:
        d[c] = d[c] / 10000
    for c in d.columns:
        d[c] = d[c].astype(int)
    X, y = d.drop(columns=[target]), d[target]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
    return X_test, y_test


BUILD = dict(student=student, adult=adult, bar_pass=bar_pass, **{k: (lambda k=k: acs(k)) for k in ACS})


# ------------------------------------------------------------------------------------------- audit inputs
def fingerprint(df):
    """SHA-256 of the test features and labels, written as CSV (independent of the pandas dtype details)."""
    return hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()


def build(name, force=False):
    out = os.path.join(AUDIT, f"{name}.csv")
    if os.path.exists(out) and not force:
        print(f"{name}: already built ({out})")
        return
    print(f"{name}: building the test set", flush=True)
    X_test, y_test = BUILD[name]()
    data = pd.concat([X_test.reset_index(drop=True), pd.DataFrame({"y_test": y_test}).reset_index(drop=True)], axis=1)
    # round-trip through CSV, as in the original pipeline, so that the dtypes are those of the files audited
    data = pd.read_csv(io.StringIO(data.to_csv(index=False)))
    meta = json.load(open(os.path.join(PRED, f"{name}.json")))
    got = fingerprint(data)
    if got != meta["sha256_test_set"]:
        sys.exit(f"{name}: the rebuilt test set differs from the one of the paper (SHA-256 {got[:12]}... instead of "
                 f"{meta['sha256_test_set'][:12]}...). Check the version of the raw data.")
    pred = pd.read_csv(os.path.join(PRED, f"{name}.csv"))
    assert len(pred) == len(data), name
    data["predictions"] = pred["predictions"].to_numpy()
    os.makedirs(AUDIT, exist_ok=True)
    data.to_csv(out, index=False)
    sel = {k: meta[k] for k in ("selectors", "protected_attributes", "max_depth")}
    json.dump(sel, open(os.path.join(AUDIT, f"{name}.json"), "w"), indent=1)
    print(f"{name}: OK, {len(data)} individuals, {len(sel['selectors'])} selectors -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--force", action="store_true", help="rebuild the audit inputs even if they exist")
    a = ap.parse_args()
    for name in a.datasets.split(","):
        build(name, a.force)


if __name__ == "__main__":
    main()
