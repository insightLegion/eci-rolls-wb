#!/bin/bash
# eng-lowres: stream ONE file from Modal volume eci-crnn to the Vast box /vol (size checked); parallel copies for speed.
set -uo pipefail
IP=$1; PORT=$2; f=$3; want=$4
S=/tmp/claude-1002/-home-sarthak-projects-eci-data/eac5c043-de53-59fe-9b4f-26c8e3508611/scratchpad
M=/home/sarthak/projects/eci-data/venv/bin/modal; SSH="$S/box/ssh.sh $IP $PORT"
for t in 1 2 3; do
  $M volume get eci-crnn /$f - 2>/dev/null | head -c $want | $SSH "cat > /vol/$f.p2 && mv /vol/$f.p2 /vol/$f" 2>/dev/null
  have=$($SSH "stat -c %s /vol/$f" 2>/dev/null | tail -1)
  [ "$have" = "$want" ] && { echo "$(date +%T) ok $f $have"; exit 0; }
  echo "retry $f have=$have want=$want"
done
