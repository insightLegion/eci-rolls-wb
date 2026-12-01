#!/bin/bash
# Rent and start one Vast GPU box for eci-rolls OCR (2026-11-28). Runs on dev-vps-3.
#   vast/launch.sh OFFER_ID LABEL [SLOTS]      e.g. vast/launch.sh 58901414 eci-3090x4
#   vast/launch.sh --id INSTANCE_ID LABEL [SLOTS]   set up an instance that already runs (same steps after the rent)
# Steps: create the instance (Ubuntu 24.04, ssh, onstart puts the eci-vast key with root ownership), wait for ssh, copy the code
# (shallow git bundle of branch gpu), the gold set and the hub token (0600), run box_setup.sh (TensorRT fp16, 4 servers per GPU),
# a gold run (builds the engines; its output is kept for a CPU/GPU check), then vast/workers.py with SLOTS copies (default:
# 2 OCR processes per CPU the box gets, SLOTS = CPUs). Box address in $S/boxes/<label>. The budget guard destroys eci-* boxes.
set -euo pipefail
ID=""; if [ "$1" = --id ]; then ID=$2; shift 2; else OFFER=$1; shift; fi
LABEL=$1; SLOTS=${2:-}
S=/tmp/claude-1002/-home-sarthak-projects-eci-data/eac5c043-de53-59fe-9b4f-26c8e3508611/scratchpad
V=$S/vvenv/bin/vastai; R=$HOME/projects/s1d-labs/eci-rolls-gpu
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
for i in $(seq 1 60); do
  st=$($V show instance "$ID" --raw 2>/dev/null | python3 -c "import json,sys;d=json.load(sys.stdin);print((d or {}).get('actual_status'))" 2>/dev/null || true)
  [ "$st" = running ] && break; sleep 10
done
[ "$st" = running ] || { echo "$LABEL: not running after 10 min ($st); destroying"; $V destroy instance "$ID" -y; exit 1; }
T=$($V show instance "$ID" --raw | python3 -c "import json,sys;d=json.load(sys.stdin);print(d['public_ipaddr'],d['ports']['22/tcp'][0]['HostPort'])")
echo "$ID $T" > $S/boxes/$LABEL
read IP PORT <<<"$T"
ok=0; for i in $(seq 1 12); do $S/box/ssh.sh $IP $PORT true 2>/dev/null && { ok=1; break; }; sleep 8; done
if [ $ok = 0 ]; then    # some hosts time out on the direct port (banner exchange): use Vast's ssh proxy
  T=$($V show instance "$ID" --raw | python3 -c "import json,sys;d=json.load(sys.stdin);print(d['ssh_host'],d['ssh_port'])")
  read IP PORT <<<"$T"; echo "$ID $T" > $S/boxes/$LABEL; echo "$(date +%T) $LABEL: direct ssh failed, proxy $T"
  for i in $(seq 1 20); do $S/box/ssh.sh $IP $PORT true 2>/dev/null && break; sleep 8; done
fi
SC="scp -q -i $HOME/.ssh/id_ed25519_vast -o IdentitiesOnly=yes -o UserKnownHostsFile=$HOME/.ssh/known_hosts_vast -P $PORT"
B=$S/boxes/$LABEL.d; rm -rf $B && mkdir -p $B      # own folder per box: parallel launches must not share a clone
git clone -q --depth 1 --branch gpu "file://$R" $B/eci-rolls && tar -czf $B/eci-git.tgz -C $B/eci-rolls .git
echo "$(date +%T) $LABEL: code $(git -C $B/eci-rolls rev-parse --short HEAD)"
$S/box/ssh.sh $IP $PORT 'umask 077; : > /root/hub.env' 2>/dev/null
for i in 1 2 3; do     # the copy through the ssh proxy can arrive cut: check the sha256 on the box
  $SC $B/eci-git.tgz $S/box/gold.tgz $R/vast/box_setup.sh $R/vast/gold_run.py root@$IP:/root/
  want="$(sha256sum $B/eci-git.tgz $S/box/gold.tgz | awk '{print $1}' | tr '\n' ' ')"
  have="$($S/box/ssh.sh $IP $PORT 'sha256sum /root/eci-git.tgz /root/gold.tgz' 2>/dev/null | awk '{print $1}' | tr '\n' ' ')"
  [ "$want" = "$have" ] && break; echo "$(date +%T) $LABEL: copy $i cut, again"
done
[ "$want" = "$have" ] || { echo "$LABEL: copy failed 3 times"; exit 1; }
$SC ~/.config/eci/vast-hub.env root@$IP:/root/hub.env
# servers per GPU by VRAM: one server with 7 models x 2 TensorRT sessions holds ~4.2 GB (RTX 5060 Ti); 4 per GPU on 24 GB,
# 2 on 10-16 GB (4 per GPU on 16 GB failed: CUBLAS allocation)
GRAM=$($V show instance "$ID" --raw | python3 -c "import json,sys;print(int(json.load(sys.stdin)['gpu_ram']))")
PROCS=${ECI_GPU_PROCS:-$([ "$GRAM" -ge 20000 ] && echo 4 || echo 2)}
echo "$(date +%T) $LABEL: GPU RAM $GRAM MB -> $PROCS servers per GPU"
# a box that ran an older bundle (--id): its servers stop and /app is replaced by this bundle (no workers run before this step)
$S/box/ssh.sh $IP $PORT "pkill -f 'gpu_crnn.py serv[e]' || true; rm -rf /app /run/eci; chmod 600 /root/hub.env; tar -xzf /root/gold.tgz -C /root; ECI_GPU_LIST=${ECI_GPU_LIST:-} ECI_GPU_PRECISION=f32 ECI_GPU_TRT=1 ECI_GPU_PROCS=$PROCS bash /root/box_setup.sh 2>&1 | tail -2" 2>&1 | grep -v -E "Welcome|Have fun"
# CPUs we pay for: the cgroup quota where the host sets one, else Vast's cpu_cores_effective of the instance
CPUS=$($S/box/ssh.sh $IP $PORT 'cat /sys/fs/cgroup/cpu.max 2>/dev/null || true' 2>/dev/null | awk '$1 != "max" && $2 > 0 {print int($1/$2)}' | tail -1 || true)
[ -n "$CPUS" ] || CPUS=$($V show instance "$ID" --raw | python3 -c "import json,sys;print(int(json.load(sys.stdin)['cpu_cores_effective']))")
SLOTS=${SLOTS:-$CPUS}
echo "$(date +%T) $LABEL: $CPUS CPUs (quota), $SLOTS slots; warm (one server builds the TensorRT engines, the others load them)"
M=/app/models; $S/box/ssh.sh $IP $PORT "cd /app && /venv/bin/python eciocr/prod/gpu_crnn.py warm --socks \$(ls /run/eci/*.sock | tr '\n' , | sed 's/,\$//') \
  --crnn $M/j5r2_s11x0 --crnn $M/j5r2_s9x0 --crnn $M/j5r2_s4x0 --crnn $M/j5r2_s3x0 --crnn $M/job2_boost_softx0 --crnn $M/job2_boost_hmsx0 \
  --crnn $M/job2_boost_softgrux0 2>&1 | tail -n 3" 2>&1 | grep -v -E "Welcome|Have fun"
echo "$(date +%T) $LABEL: gold run"
$S/box/ssh.sh $IP $PORT 'cd /root && /venv/bin/python gold_run.py gold/q_j5r4F.txt out_trt --jobs 16 --gpu 2>&1 | tail -1' 2>&1 | grep -v -E "Welcome|Have fun"
# gate: no hub work unless the box's gold output has no unflagged value different from the reference (vast/gold_gate.py)
rm -rf $B/out_trt; $S/box/ssh.sh $IP $PORT 'cd /root && tar -czf - out_trt' 2>/dev/null | tar -xzf - -C $B
if ! python3 $R/vast/gold_gate.py $B/out_trt; then echo "$(date +%T) $LABEL: GOLD GATE FAILED: no workers started (box left running for a look)"; exit 1; fi
$S/box/ssh.sh $IP $PORT "nohup /venv/bin/python /app/vast/workers.py --project eci-rolls-hi-ocr --slots $SLOTS --workers 2 --hours 20 > /root/workers.log 2>&1 &
sleep 30; echo \"ocr tasks: \$(pgrep -fc '^/venv/bin/python ocr_any_task.py\$')\"" 2>&1 | grep -v -E "Welcome|Have fun"
echo "$(date +%T) $LABEL: started ($ID $IP $PORT)"
