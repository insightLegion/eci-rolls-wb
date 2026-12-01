#!/bin/bash
# evalset.sh SET [SETS.json] [MODELDIR] [ENV K=V ...]: run SET on (1) the low-res test PDFs (DR + GE, then SSR finals with the
# draft records), (2) the English gold PDFs (no draft), (3) the Goa / Assam 2027-truth PDFs; then score (1) and (2).
set -uo pipefail
SET=$1; SETS=${2:-}; MD=${3:-}; shift 3 || shift $#
EX=(); for kv in "$@"; do EX+=(--env "$kv"); done
P=/root/venv/bin/python; RS="$P /root/kit/run_set.py /root/kit/repo $SET"
[ -n "$SETS" ] && RS="$RS --sets $SETS"; [ -n "$MD" ] && RS="$RS --models $MD"
O=/root/out/$SET${TAG:-}; mkdir -p $O
T=$(python3 -c "import json;p=json.load(open('/root/kit/picks.json'))['test'];print(' '.join(sorted({k for x in p for k in [v[0].split('/')[-1] for v in x['keys'].values()]})))")
LOWT=(); FIRT=(); HIT=()
for f in $T; do case $f in *FinalRoll-Revision1*) FIRT+=(/root/pdf/*__$f);; *-S13-*-FC-*|2024-FC-EROLLGEN-S13*) HIT+=(/root/pdf/*__$f);; *) LOWT+=(/root/pdf/*__$f);; esac; done
$RS $O/low "${LOWT[@]}" --workers 3 --jobs 8 "${EX[@]}" > $O/low.log 2>&1
$RS $O/fir "${FIRT[@]}" --draft $O/low --workers 3 --jobs 8 "${EX[@]}" > $O/fir.log 2>&1
$RS $O/hi "${HIT[@]}" --workers 3 --jobs 8 "${EX[@]}" > $O/hi.log 2>&1
$RS $O/gold /root/kit/gold/pdf/*.pdf --workers 3 --jobs 8 "${EX[@]}" > $O/gold.log 2>&1
$RS $O/goa /root/kit/englang/*.pdf --workers 3 --jobs 8 "${EX[@]}" > $O/goa.log 2>&1
$P /root/kit/gold/score_eng.py $O/gold --gold /root/kit/gold/gold.jsonl --boot 200 --out $O/gold.score.json > $O/gold.score.txt 2>&1
grep -c ok $O/*.log; grep -h FAILED $O/*.log | head -3
echo "evalset $SET done"
