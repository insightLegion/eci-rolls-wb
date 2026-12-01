#!/bin/bash
# eng-lowres: stream training inputs from Modal volume eci-crnn to the Vast box /vol (no local copies). Sizes checked.
set -uo pipefail
IP=$1; PORT=$2
S=/tmp/claude-1002/-home-sarthak-projects-eci-data/eac5c043-de53-59fe-9b4f-26c8e3508611/scratchpad
M=/home/sarthak/projects/eci-data/venv/bin/modal
SSH="$S/box/ssh.sh $IP $PORT"
files=(job4/gold_acs.json job4/gold_epics.json)
for r in job4_r2b_sa job4_r1_g2 job4_r3_dbS job4_r3_d3S; do for f in best.pt charset.json arch.json; do files+=(out/$r/$f); done; done
files+=(job3_empty.tar job4_s25stamp.tar job4_s25stamp2.tar job4_s25stamp3.tar eng_2027.tar job4_synth2.tar job3_real_sir_d35.tar job4_pseudo1_d35.tar job3_r2_real2_d35.tar)
declare -A SZ
for d in / /job4 /out/job4_r2b_sa /out/job4_r1_g2 /out/job4_r3_dbS /out/job4_r3_d3S; do
  while IFS=$'\t' read -r f s; do SZ[$f]=$s; done < <($M volume ls eci-crnn $d --json | python3 -c "import json,sys; [print(x['filename'] + '\t' + str(x['size'])) for x in json.load(sys.stdin)]")
done
for f in "${files[@]}"; do
  want=${SZ[$f]:-}
  [ -n "$want" ] || { echo "NO SIZE $f"; continue; }
  have=$($SSH "stat -c %s /vol/$f 2>/dev/null" 2>/dev/null | tail -1)
  [ "$have" = "$want" ] && { echo "ok (there) $f"; continue; }
  for t in 1 2 3; do
    $M volume get eci-crnn /$f - 2>/dev/null | head -c $want | $SSH "mkdir -p /vol/$(dirname $f) && cat > /vol/$f.part && mv /vol/$f.part /vol/$f" 2>/dev/null
    have=$($SSH "stat -c %s /vol/$f" 2>/dev/null | tail -1)
    [ "$have" = "$want" ] && { echo "$(date +%T) ok $f $have"; break; }
    echo "retry $f have=$have want=$want"
  done
done
echo modal_to_box done
