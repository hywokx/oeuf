#!/usr/bin/env bash
# Reproduce all the experiments of the paper, one process at a time, one thread per process.
#   bash run_all.sh            full run (about 8 hours on an Apple M4 Max; see README.md for the details)
#   bash run_all.sh --quick    smoke test of the whole pipeline (a few minutes)
# Run scripts/download_data.py first. Results go to results/ (or to $OEUF_RESULTS).
# Fairlearn is not run here (about 12 hours in total): see experiments/fairlearn_check.py.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY=${PYTHON:-python}
step() { echo "=== $(date '+%F %T') $*"; }

if [[ "${1:-}" == "--quick" ]]; then
  export OEUF_RESULTS=${OEUF_RESULTS:-results_quick}
  step "counts (Fig. 1, Tables 2 and 3)"; $PY experiments/counts.py
  step "timing (1 run)";                  $PY experiments/timing.py --reps 1
  step "MSD (Student and ACS Mobility, 1 run)"
  $PY experiments/msd_timing.py --datasets student,acs_mobility --reps 1
  step "cross-checks (maximum depth)";    $PY experiments/check.py --max-depth-only
  step "Table 2";                         $PY experiments/tables.py
  step "scaling (ACS Mobility, k = 9 to 11, MSD limit 60 s)"
  $PY experiments/scaling.py --dataset acs_mobility --extras MAR,SCHL6 --budget 60 --msd-limit 60 --msd-stop
  $PY experiments/scaling_summary.py > /dev/null
  step "done: see $OEUF_RESULTS/"
  exit 0
fi

step "counts (Fig. 1, Tables 2 and 3)";   $PY experiments/counts.py                      # < 1 min
step "timing (median of 5 runs)";         $PY experiments/timing.py --reps 5             # ~ 1 min
step "MSD (median of 5 runs)";            $PY experiments/msd_timing.py --reps 5         # ~ 12 min
step "MSD on ACS Income (3 runs)"                                                        # ~ 2 h 30
$PY experiments/msd_timing.py --datasets acs_income --reps 3 --time-limit 4000
step "cross-checks";                      $PY experiments/check.py                       # < 1 min
step "Table 2";                           $PY experiments/tables.py
step "scaling"                                                                           # ~ 5 h
$PY experiments/scaling.py --dataset acs_employment --extras MAR,SCHL6,ESP,MIG,MIL,ANC,RELP --msd-stop
$PY experiments/scaling.py --dataset acs_mobility --extras MAR,SCHL6,MIL,ANC,GCL,ESR,WKHP,COW,JWMNP,RELP,PINCP --msd-stop
$PY experiments/scaling.py --dataset acs_public_coverage --extras MAR,SCHL6,ESP,MIG,MIL,ANC,PINCP,ESR,FER --msd-stop
$PY experiments/scaling.py --dataset acs_income --extras COW,MAR,SCHL6,WKHP,RELP,OCCP10 --methods oeuf_all,no_pruning,count_tables,oeuf_most
for q in 100 10; do
  $PY experiments/scaling.py --dataset acs_income --recode POBP:$q --methods oeuf_all,no_pruning,count_tables,oeuf_most,msd --tag _values
done
$PY experiments/scaling_summary.py > /dev/null
step "done: see ${OEUF_RESULTS:-results}/"
