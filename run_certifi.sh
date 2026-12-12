#!/usr/bin/env bash
# Comparison with the exact branch-and-bound search of CertIFI (certifi-learn), the most recent exact method for the
# most unfair subgroup. Needs: pip install certifi-learn. About 30 minutes on one core.
# Usage: bash run_certifi.sh   (PYTHON=... to choose the interpreter, OEUF_RESULTS=... for the output folder)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
step() { echo; echo "=== $(date +%H:%M:%S) $1"; }

step "Table 2: OEUF-Most vs CertIFI (MSD and SPSF bounds), median of 5 runs"
$PY experiments/certifi_compare.py --reps 5

M=oeuf_most,certifi_msd,certifi_spsf
step "scaling: OEUF-Most vs CertIFI, more attributes (budget 300 s)"
$PY experiments/scaling.py --dataset acs_employment --extras MAR,SCHL6,ESP,MIG,MIL,ANC,RELP --methods $M --tag _certifi
$PY experiments/scaling.py --dataset acs_mobility --extras MAR,SCHL6,MIL,ANC,GCL,ESR,WKHP,COW,JWMNP,RELP,PINCP --methods $M --tag _certifi
$PY experiments/scaling.py --dataset acs_public_coverage --extras MAR,SCHL6,ESP,MIG,MIL,ANC,PINCP,ESR,FER --methods $M --tag _certifi
$PY experiments/scaling.py --dataset acs_income --extras COW,MAR,SCHL6,WKHP,RELP,OCCP10 --methods $M --tag _certifi

step "scaling: OEUF-Most vs CertIFI, more values of the place of birth"
for q in 100 10; do
  $PY experiments/scaling.py --dataset acs_income --recode POBP:$q --methods $M --tag _certifi_values
done
step "done"
