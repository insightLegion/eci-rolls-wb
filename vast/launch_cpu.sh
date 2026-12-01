#!/bin/bash
# Rent and start one Vast box for eci-rolls OCR on its CPUs (kl-final, 2026-12-01; pattern of launch.sh without the GPU parts).
#   vast/launch_cpu.sh OFFER_ID LABEL GATE_CASES CPU_REF [SLOTS]   |   vast/launch_cpu.sh --id INSTANCE_ID LABEL GATE_CASES CPU_REF [SLOTS]
# GATE_CASES: kl_gate.py cases (cases.json + PDFs, draft records, hints); CPU_REF: kl_gate.py output of this server for them.
# The box runs kl_gate.py on its CPU; kl_gate_cmp.py must find the same records and no unflagged value difference. With START=1
# it then starts vast/workers.py --cpu --project eci-rolls-all-ocr with SLOTS copies x 2 OCR processes (default SLOTS =
# min(CPUs, RAM GB) / 2); else the box waits (vast/launch_kl.sh --start-cpu LABEL). Label eci-* (the guard destroys eci-* boxes).
set -euo pipefail
ID=""; if [ "$1" = --id ]; then ID=$2; shift 2; else OFFER=$1; shift; fi
LABEL=$1; PAR=$2; REF=$3; SLOTS=${4:-}
S=/tmp/claude-1002/-home-sarthak-projects-eci-data/eac5c043-de53-59fe-9b4f-26c8e3508611/scratchpad
V=$S/vvenv/bin/vastai; R=$(cd "$(dirname "$0")/.." && pwd)
case "$LABEL" in eci-*) ;; *) echo "label must start with eci- (budget guard)"; exit 2;; esac
mkdir -p $S/boxes
PK=$(cat ~/.ssh/id_ed25519_vast.pub)
OS="mkdir -p /root/.ssh; grep -q eci-vast /root/.ssh/authorized_keys 2>/dev/null || echo '$PK' >> /root/.ssh/authorized_keys; chown root:root /root /root/.ssh /root/.ssh/authorized_keys; chmod 700 /root /root/.ssh; chmod 600 /root/.ssh/authorized_keys"
if [ -z "$ID" ]; then
  out=$($V create instance "$OFFER" --image ubuntu:24.04 --disk 60 --ssh --direct --label "$LABEL" --onstart-cmd "$OS" --raw 2>&1 || true)
  ID=$(printf '%s' "$out" | grep -o '"new_contract": *[0-9]*' | grep -o '[0-9]*$' || true)
  [ -n "$ID" ] || { echo "create failed for offer $OFFER: $(printf '%s' "$out" | tail -c 300)"; exit 1; }
fi
echo "$(date +%T) $LABEL: instance $ID"
st=""
for i in $(seq 1 60); do
  st=$($V show instance "$ID" --raw 2>/dev/null | python3 -c "import json,sys;d=json.load(sys.stdin);print((d or {}).get('actual_status'))" 2>/dev/null || true)
  [ "$st" = running ] && break; sleep 10
done
[ "$st" = running ] || { echo "$LABEL: not running after 10 min ($st); destroying"; $V destroy instance "$ID" -y; exit 1; }
T=$($V show instance "$ID" --raw | python3 -c "import json,sys;d=json.load(sys.stdin);print(d['public_ipaddr'],d['ports']['22/tcp'][0]['HostPort'])")
echo "$ID $T" > $S/boxes/$LABEL
read IP PORT <<<"$T"
ok=0; for i in $(seq 1 12); do $S/box/ssh.sh $IP $PORT true 2>/dev/null && { ok=1; break; }; sleep 8; done
if [ $ok = 0 ]; then
  T=$($V show instance "$ID" --raw | python3 -c "import json,sys;d=json.load(sys.stdin);print(d['ssh_host'],d['ssh_port'])")
  read IP PORT <<<"$T"; echo "$ID $T" > $S/boxes/$LABEL; echo "$(date +%T) $LABEL: direct ssh failed, proxy $T"
  for i in $(seq 1 20); do $S/box/ssh.sh $IP $PORT true 2>/dev/null && break; sleep 8; done
fi
SC="scp -q -i $HOME/.ssh/id_ed25519_vast -o IdentitiesOnly=yes -o UserKnownHostsFile=$HOME/.ssh/known_hosts_vast -P $PORT"
B=$S/boxes/$LABEL.d; rm -rf $B && mkdir -p $B
BR=$(git -C $R rev-parse --abbrev-ref HEAD)
if [ -n "${BUNDLE:-}" ]; then      # one shared bundle dir for parallel launches (eci-git.tgz + gate.tar + COMMIT): less local disk
  ln -s "$BUNDLE/eci-git.tgz" $B/eci-git.tgz; ln -s "$BUNDLE/gate.tar" $B/gate.tar
  echo "$(date +%T) $LABEL: code $(cat $BUNDLE/COMMIT) (bundle $BUNDLE)"
else
  git clone -q --depth 1 --branch "$BR" "file://$R" $B/eci-rolls && tar -czf $B/eci-git.tgz -C $B/eci-rolls .git
  tar -cf $B/gate.tar -C "$PAR" .
  echo "$(date +%T) $LABEL: code $(git -C $B/eci-rolls rev-parse --short HEAD) ($BR)"
fi
$S/box/ssh.sh $IP $PORT 'umask 077; : > /root/hub.env' 2>/dev/null
for i in 1 2 3; do
  $SC $B/eci-git.tgz $B/gate.tar $R/vast/box_setup_cpu.sh root@$IP:/root/
  want="$(sha256sum $B/eci-git.tgz $B/gate.tar | awk '{print $1}' | tr '\n' ' ')"
  have="$($S/box/ssh.sh $IP $PORT 'sha256sum /root/eci-git.tgz /root/gate.tar' 2>/dev/null | awk '{print $1}' | tr '\n' ' ')"
  [ "$want" = "$have" ] && break; echo "$(date +%T) $LABEL: copy $i cut, again"
done
[ "$want" = "$have" ] || { echo "$LABEL: copy failed 3 times"; exit 1; }
$SC ~/.config/eci/vast-hub.env root@$IP:/root/hub.env
rm -rf $B/eci-git.tgz $B/eci-rolls $B/gate.tar      # local copies (~1.5 GB per box): the box has them; the disk is tight
$S/box/ssh.sh $IP $PORT "chmod 600 /root/hub.env; bash /root/box_setup_cpu.sh 2>&1 | tail -2" 2>&1 | grep -v -E "Welcome|Have fun"
echo "$(date +%T) $LABEL: gate run (kl_gate.py, CPU)"
$S/box/ssh.sh $IP $PORT "mkdir -p /root/gate && tar -xf /root/gate.tar -C /root/gate && cd /app && rm -rf /root/gate_cpu && t0=\$(date +%s) && ECI_OCR_WORKERS=4 /venv/bin/python vast/kl_gate.py /root/gate /root/gate_cpu --jobs 12 2>&1 | tail -n 13; echo wall \$(( \$(date +%s) - t0 )) s" 2>&1 | grep -v -E "Welcome|Have fun"
rm -rf $B/gate_cpu; $S/box/ssh.sh $IP $PORT 'cd /root && tar -czf - gate_cpu' 2>/dev/null | tar -xzf - -C $B
python3 $R/vast/kl_gate_cmp.py "$REF" $B/gate_cpu || { echo "$(date +%T) $LABEL: GATE FAILED: no workers started (box left running for a look)"; exit 1; }
echo "$(date +%T) $LABEL: GATE PASSED"
[ "${START:-0}" = 1 ] || { echo "$(date +%T) $LABEL: ready ($ID $IP $PORT); workers not started (START=1 or vast/launch_kl.sh --start-cpu $LABEL)"; exit 0; }
CPUS=$($S/box/ssh.sh $IP $PORT 'cat /sys/fs/cgroup/cpu.max 2>/dev/null || true' 2>/dev/null | awk '$1 != "max" && $2 > 0 {print int($1/$2)}' | tail -1 || true)
[ -n "$CPUS" ] || CPUS=$($V show instance "$ID" --raw | python3 -c "import json,sys;print(int(json.load(sys.stdin)['cpu_cores_effective']))")
RAMG=$($V show instance "$ID" --raw | python3 -c "import json,sys;print(int(json.load(sys.stdin)['cpu_ram']) // 1024)")
SLOTS=${SLOTS:-$(( (CPUS < RAMG ? CPUS : RAMG) / 2 ))}
echo "$(date +%T) $LABEL: $CPUS CPUs, $RAMG GB RAM -> $SLOTS slots x 2 OCR processes"
timeout 90 $S/box/ssh.sh $IP $PORT "cd /app && nohup /venv/bin/python /app/vast/workers.py --cpu --slice ${KL_SLICE:-500/1000} --no-steal --project eci-rolls-all-ocr --slots $SLOTS --workers 2 --hours 20 > /root/workers.log 2>&1 < /dev/null &
sleep 30; echo \"ocr tasks: \$(pgrep -fc '^/venv/bin/python ocr_any_task.py\$')\"" 2>&1 | grep -v -E "Welcome|Have fun"
echo "$(date +%T) $LABEL: started ($ID $IP $PORT)"
