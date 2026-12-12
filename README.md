# OEUF: Optimistic Estimates for Unfairness Flagging

OEUF audits a binary classifier for **subgroup fairness**. Given the predictions of a classifier on a dataset and a
set of protected attributes (age, sex, race, ...), it finds the subgroups described by conjunctions of protected
attribute values, such as *women under 30 born abroad*, whose rate of positive predictions departs from the rate of
the whole population. The departure is measured by statistical parity subgroup fairness (SPSF), weighted by the size
of the subgroup:

    SPSF(d) = (n_d / N) |p_d - p0|

where `n_d` is the number of individuals of subgroup `d`, `p_d` their rate of positive predictions, `N` the size of the
dataset and `p0` its rate of positive predictions. A subgroup is *gamma-unfair* if its SPSF exceeds a threshold gamma.

OEUF answers two questions **exactly**, without sampling or heuristics:

- **All**: list every gamma-unfair subgroup (up to a maximum number of attributes);
- **Most**: find the most unfair subgroup, and every subgroup that reaches the same maximum SPSF.

SPSF is equal, up to a constant, to the weighted relative accuracy (WRAcc) of subgroup discovery. OEUF therefore reuses
the tight optimistic estimates of subgroup discovery to prune the search space: a branch is skipped when no
subgroup in it can be unfair, which is proved, not guessed. OEUF also reports which unfair subgroups are
statistically significant (chi-squared test with Bonferroni correction) and which ones are redundant (closed
descriptions).

This repository contains the reference implementation of OEUF and everything needed to reproduce the experiments of
the paper *Subgroup Fairness Meets Subgroup Discovery* (submitted to IDA 2027).

## Contents

```
oeuf/                    the OEUF package
  search.py              OEUF-All and OEUF-Most, two evaluation engines (bitsets, projected tuples)
  baselines.py           enumeration of all non-empty subgroups by contingency tables (NumPy and pure Python)
  stats.py               significance test, sample size N*, closed (non-redundant) descriptions
  msd.py                 MSD baseline (Nemecek et al., KDD 2025) with the open-source solver HiGHS
  data.py                loading of the audit inputs of the paper
scripts/download_data.py downloads the datasets and rebuilds the audit inputs
data/predictions/        predictions of the audited classifiers (one CSV and one JSON per dataset)
experiments/             one script per experiment of the paper (see below)
run_all.sh               runs all the experiments
requirements.txt         versions used in the paper; requirements-lock.txt: complete environment
```

## Using OEUF on your own data

```python
import pandas as pd
from oeuf import oeuf

X = pd.read_csv("my_test_set.csv").astype(str)          # one column per attribute, values as strings
pred = pd.read_csv("my_predictions.csv")["prediction"]  # 1 = positive prediction
selectors = [(a, v) for a in ["sex", "age", "race"] for v in sorted(X[a].unique())]

unfair = oeuf(X, pred, selectors, depth=3, mode="all", gamma=0.005)   # [(description, n_d, positives, SPSF)]
spsf, most_unfair = oeuf(X, pred, selectors, depth=3, mode="most")    # maximum SPSF and the subgroups reaching it
```

`depth` is the maximum number of attributes in a description. For finer control (engines, counts of evaluated
descriptions, time budgets), use `oeuf.search.search_all` and `oeuf.search.search_most` directly.

## Installation

Python 3.12 or later:

```bash
git clone https://github.com/hywokx/oeuf.git
cd oeuf
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data

The audited classifiers are the random forests of the paper. Their predictions on the test sets are stored in
`data/predictions/`, because retraining the models could give slightly different predictions with other library
versions. The datasets themselves are not redistributed: `scripts/download_data.py` downloads them, rebuilds each test
set with the same preprocessing and train/test split as for training, checks it against a SHA-256 fingerprint and
joins it with the predictions.

| Dataset | Source | Download |
|---|---|---|
| Student Performance (mathematics) | UCI Machine Learning Repository | automatic |
| Adult | UCI Machine Learning Repository | automatic |
| ACS Employment, Income, Mobility, Public Coverage, Travel Time | US Census, American Community Survey PUMS, California, 2018, 1-year, through the `folktables` package | automatic |
| Bar Passage (LSAC National Longitudinal Bar Passage Study) | Kaggle | **manual**: Kaggle requires an account |

For Bar Passage, download `bar_pass_prediction.csv` from Kaggle and place it in `data/raw/`. The file used in the paper
has SHA-256 `781166451729a7a84719a46315e4563d340d7e30854272faf1d808eb454161bf`. Then run:

```bash
python scripts/download_data.py
```

This takes about one minute; the ACS data of California take about 260 MB in `data/raw/`. The audit inputs are written to `data/audit/`.

## Reproducing the experiments

```bash
bash run_all.sh --quick    # smoke test of the whole pipeline: about 2 minutes, results in results_quick/
bash run_all.sh            # all the experiments of the paper: about 8 hours, results in results/
```

Each step can also be run alone:

| Script | Paper | Duration | Outputs (in `results/`) |
|---|---|---|---|
| `experiments/counts.py` | Fig. 1, Tables 2 and 3: search space, evaluated descriptions, unfair subgroups at every depth, most unfair subgroups, significance and redundancy | < 1 min | `counts_by_depth.csv`, `most_unfair.csv`, `table3_stats.csv`, `fig1/*.dat` |
| `experiments/timing.py` | Table 2: running times of OEUF-All, the search without pruning, contingency tables and OEUF-Most (median of 5 runs) | 1 min | `timing.csv`, `timing_runs.csv` |
| `experiments/msd_timing.py` | Table 2: running time of MSD (median of 5 runs; ACS Income: 3 runs) | 12 min + 2 h 30 for ACS Income | `msd_runs.csv` |
| `experiments/check.py` | cross-checks between independent methods (see below) | < 1 min | `checks.csv` |
| `experiments/tables.py` | Table 2 (LaTeX and Markdown) | seconds | `table2.tex`, `table2.md` |
| `experiments/scaling.py`, `scaling_summary.py` | Sect. 6.4: scaling to search spaces of more than 10^9 subgroups | about 5 h, mostly MSD (30 min limit per run) | `scaling/*.csv`, `scaling/scaling.md` |
| `experiments/fairlearn_check.py` | Sect. 6.2: same unfair subgroups with Fairlearn (optional, not in `run_all.sh`) | about 12 h | `fairlearn.csv` |
| `experiments/support_ablation.py` | Sect. 6.2: OEUF-All against pruning by the minimum support alone | seconds | `support_ablation.csv` |
| `experiments/fisher_check.py` | Sect. 6.5: Fisher exact test instead of Pearson's test | seconds | `fisher.csv` |
| `run_certifi.sh` (`certifi_compare.py`, `scaling.py`) | Sect. 6.3–6.4: comparison with the exact branch-and-bound search of CertIFI (optional, needs `pip install certifi-learn`) | about 10 min | `certifi.csv`, `scaling/*_certifi*.csv` |

**Cross-checks.** `check.py` verifies, at every depth and on every dataset, that OEUF-All returns exactly the same
unfair subgroups, with the same SPSF, as an enumeration of all non-empty subgroups by contingency tables; that the
search without pruning and two implementations of contingency tables agree; that the two evaluation engines agree; that
OEUF-Most returns exactly the subgroups of maximum SPSF; and that every MSD run that proved optimality finds the same
maximum. The paper's results pass all checks.

**Running times.** Times are measured on one core, one process at a time, and include building the tables of the
search engine. The paper's times were measured on an Apple Mac Studio (M4 Max) with Python 3.14.6 and the versions of
`requirements-lock.txt`; other machines give other times, but the same counts and the same ratios in order of
magnitude. The counts (evaluated descriptions, unfair subgroups, SPSF) are deterministic.

## Contributors

OEUF was designed and first implemented by **Brieuc Richoux** during his internship in the Lacodam team (now [Hywokx](https://hywokx.alaua.fr/))
at IRISA (Univ Rennes, CNRS, Inria, INSA Rennes), supervised by
**[Peggy Cellier](https://people.irisa.fr/Peggy.Cellier/)**,
**[Tassadit Bouadi](https://fr.linkedin.com/in/tassaditbouadi)** and
**[Alexandre Termier](https://atermier.alaua.fr/)**.

**Use of generative AI.** This repository started from the implementation written by Brieuc Richoux during his
internship, which was then rewritten by Claude Opus 5.5 (Anthropic, reasoning effort: high) into the faster
implementation published here, together with the experiment scripts, the data download script and this README;
Claude also ran the experiments of the paper, while the OEUF algorithm and the research questions are the authors'
own, and the authors directed and reviewed all the AI-assisted work and take full responsibility for the content of
this repository.

## Citation

If you use OEUF, please cite the paper (submitted to IDA 2027; the reference will be updated after review):

```bibtex
@inproceedings{richoux2027oeuf,
  title     = {Subgroup Fairness Meets Subgroup Discovery},
  author    = {Richoux, Brieuc and Bouadi, Tassadit and Cellier, Peggy and Termier, Alexandre},
  booktitle = {Advances in Intelligent Data Analysis (IDA 2027)},
  note      = {Submitted},
  year      = {2027}
}
```

## License

The code and the prediction files are released under the MIT License (see `LICENSE`). The datasets keep their own
licenses: the UCI datasets are under CC BY 4.0, the ACS data are public data of the US Census Bureau, and Bar Passage
follows the terms of its Kaggle page.
