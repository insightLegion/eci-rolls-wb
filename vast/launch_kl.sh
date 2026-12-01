#!/bin/bash
# Kerala runs (kl-final, 2026-12-01): rent and set up one Vast GPU box, then the Malayalam gate; workers only with --start.
#   vast/launch_kl.sh OFFER_ID LABEL GATE_CASES CPU_REF       rent, setup (box_setup.sh, TensorRT fp16 clip graph as production),
#                                                             warm the malH4 CRNNs, kl_gate.py on GATE_CASES with the GPU, compare
#                                                             with CPU_REF (kl_gate_cmp.py); no hub work
#   vast/launch_kl.sh --start LABEL [SLOTS]                   start vast/workers.py on eci-rolls-all-ocr (GPU CRNNs)
#   vast/launch_kl.sh --start-cpu LABEL [SLOTS]               the same, CRNNs on the CPU (workers.py --cpu; if the gate failed)
# Box address in $S/boxes/<label>. Label eci-kl-* (the budget guard destroys eci-* boxes).
set -euo pipefail
S=/tmp/claude-1002/-home-sarthak-projects-eci-data/eac5c043-de53-59fe-9b4f-26c8e3508611/scratchpad
V=$S/vvenv/bin/vastai; R=$(cd "$(dirname "$0")/.." && pwd)
SSH=$S/box/ssh.sh
if [ "$1" = --start ] || [ "$1" = --start-cpu ]; then
  MODE=$1; LABEL=$2; SLOTS=${3:-}
  read ID IP PORT < $S/boxes/$LABEL
  CPUS=$($SSH $IP $PORT 'cat /sys/fs/cgroup/cpu.max 2>/dev/null || true' 2>/dev/null | awk '$1 != "max" && $2 > 0 {print int($1/$2)}' | tail -1 || true)
  [ -n "$CPUS" ] || CPUS=$($V show instance "$ID" --raw | python3 -c "import json,sys;print(int(json.load(sys.stdin)['cpu_cores_effective']))")
  RAMG=$($V show instance "$ID" --raw | python3 -c "import json,sys;print(int(json.load(sys.stdin)['cpu_ram']) // 1024)")
  SLOTS=${SLOTS:-$(( (CPUS < RAMG ? CPUS : RAMG) ))}
  CPUFLAG=""; [ "$MODE" = --start-cpu ] && { CPUFLAG=--cpu; SLOTS=${3:-$(( (CPUS < RAMG ? CPUS : RAMG) / 2 ))}; }
  W=$([ -n "$CPUFLAG" ] && echo 2 || echo 2)
  echo "$(date +%T) $LABEL: $CPUS CPUs, $RAMG GB -> $SLOTS slots x $W OCR processes $CPUFLAG"
  timeout 90 $SSH $IP $PORT "cd /app && LD_LIBRARY_PATH=/venv/lib/python3.12/site-packages/tensorrt_libs nohup /venv/bin/python /app/vast/workers.py $CPUFLAG --slice ${KL_SLICE:-500/1000} --no-steal --project eci-rolls-all-ocr --slots $SLOTS --workers $W --hours 20 > /root/workers.log 2>&1 < /dev/null &
  sleep 30; echo \"ocr tasks: \$(pgrep -fc '^/venv/bin/python ocr_any_task.py\$')\"" 2>&1 | grep -v -E "Welcome|Have fun"
  exit 0
fi
OFFER=$1; LABEL=$2; CASES=$3; REF=$4
case "$LABEL" in eci-kl-*) ;; *) echo "label must start with eci-kl-"; exit 2;; esac
mkdir -p $S/boxes
PK=$(cat ~/.ssh/id_ed25519_vast.pub)
OS="mkdir -p /root/.ssh; grep -q eci-vast /root/.ssh/authorized_keys 2>/dev/null || echo '$PK' >> /root/.ssh/authorized_keys; chown root:root /root /root/.ssh /root/.ssh/authorized_keys; chmod 700 /root /root/.ssh; chmod 600 /root/.ssh/authorized_keys"
out=$($V create instance "$OFFER" --image ubuntu:24.04 --disk 80 --ssh --direct --label "$LABEL" --onstart-cmd "$OS" --raw 2>&1 || true)
ID=$(printf '%s' "$out" | grep -o '"new_contract": *[0-9]*' | grep -o '[0-9]*$' || true)
[ -n "$ID" ] || { echo "create failed for offer $OFFER: $(printf '%s' "$out" | tail -c 300)"; exit 1; }
echo "$(date +%T) $LABEL: instance $ID"; echo "$ID - -" > $S/boxes/$LABEL
st=""
for i in $(seq 1 60); do
  st=$($V show instance "$ID" --raw 2>/dev/null | python3 -c "import json,sys;d=json.load(sys.stdin);print((d or {}).get('actual_status'))" 2>/dev/null || true)
  [ "$st" = running ] && break; sleep 10
done
[ "$st" = running ] || { echo "$LABEL: not running after 10 min ($st); destroying"; $V destroy instance "$ID" -y; exit 1; }
T=$($V show instance "$ID" --raw | python3 -c "import json,sys;d=json.load(sys.stdin);print(d['public_ipaddr'],d['ports']['22/tcp'][0]['HostPort'])")
echo "$ID $T" > $S/boxes/$LABEL; read IP PORT <<<"$T"
ok=0; for i in $(seq 1 12); do $SSH $IP $PORT true 2>/dev/null && { ok=1; break; }; sleep 8; done
if [ $ok = 0 ]; then
  T=$($V show instance "$ID" --raw | python3 -c "import json,sys;d=json.load(sys.stdin);print(d['ssh_host'],d['ssh_port'])")
  read IP PORT <<<"$T"; echo "$ID $T" > $S/boxes/$LABEL; echo "$(date +%T) $LABEL: direct ssh failed, proxy $T"
  for i in $(seq 1 20); do $SSH $IP $PORT true 2>/dev/null && break; sleep 8; done
fi
SC="scp -q -i $HOME/.ssh/id_ed25519_vast -o IdentitiesOnly=yes -o UserKnownHostsFile=$HOME/.ssh/known_hosts_vast -P $PORT"
B=$S/boxes/$LABEL.d; rm -rf $B && mkdir -p $B
BR=$(git -C $R rev-parse --abbrev-ref HEAD)
git clone -q --depth 1 --branch "$BR" "file://$R" $B/eci-rolls && tar -czf $B/eci-git.tgz -C $B/eci-rolls .git
tar -cf $B/gate.tar -C "$CASES" .
echo "$(date +%T) $LABEL: code $(git -C $B/eci-rolls rev-parse --short HEAD) ($BR)"
$SSH $IP $PORT 'umask 077; : > /root/hub.env' 2>/dev/null
for i in 1 2 3; do
  $SC $B/eci-git.tgz $B/gate.tar $R/vast/box_setup.sh root@$IP:/root/
  want="$(sha256sum $B/eci-git.tgz $B/gate.tar | awk '{print $1}' | tr '\n' ' ')"
  have="$($SSH $IP $PORT 'sha256sum /root/eci-git.tgz /root/gate.tar' 2>/dev/null | awk '{print $1}' | tr '\n' ' ')"
  [ "$want" = "$have" ] && break; echo "$(date +%T) $LABEL: copy $i cut, again"
done
[ "$want" = "$have" ] || { echo "$LABEL: copy failed 3 times"; exit 1; }
$SC ~/.config/eci/vast-hub.env root@$IP:/root/hub.env
rm -rf $B/eci-git.tgz $B/eci-rolls $B/gate.tar      # local copies (~1.5 GB per box): the box has them; the disk is tight
GRAM=$($V show instance "$ID" --raw | python3 -c "import json,sys;print(int(json.load(sys.stdin)['gpu_ram']))")
PROCS=${ECI_GPU_PROCS:-$([ "$GRAM" -ge 20000 ] && echo 4 || echo 2)}
echo "$(date +%T) $LABEL: GPU RAM $GRAM MB -> $PROCS servers per GPU"
$SSH $IP $PORT "chmod 600 /root/hub.env; apt-get install -y -q --no-install-recommends tesseract-ocr-mal >/dev/null 2>&1 || (apt-get update -q >/dev/null && apt-get install -y -q --no-install-recommends tesseract-ocr tesseract-ocr-mal tesseract-ocr-eng >/dev/null); ECI_GPU_PRECISION=f32 ECI_GPU_TRT=1 ECI_GPU_PROCS=$PROCS bash /root/box_setup.sh 2>&1 | tail -2; ls /usr/share/tesseract-ocr/5/tessdata/" 2>&1 | grep -v -E "Welcome|Have fun"
M=/app/models
echo "$(date +%T) $LABEL: warm malH4 (TensorRT engines)"
$SSH $IP $PORT "cd /app && LD_LIBRARY_PATH=/venv/lib/python3.12/site-packages/tensorrt_libs /venv/bin/python eciocr/prod/gpu_crnn.py warm --socks \$(ls /run/eci/*.sock | tr '\n' , | sed 's/,\$//') \
  --crnn $M/lang_mal_r2a_quarter_q0 --crnn $M/lang_mal_r2a_half_q0 --crnn $M/lang_mal_r2b_3q_q0 --crnn $M/lang_mal_r2b_base_q0 2>&1 | tail -n 3" 2>&1 | grep -v -E "Welcome|Have fun"
echo "$(date +%T) $LABEL: gate run (12 PDFs, GPU)"
$SSH $IP $PORT "mkdir -p /root/gate && tar -xf /root/gate.tar -C /root/gate && cd /app && rm -rf /root/gate_gpu && ECI_CRNN_GPU=\$(ls /run/eci/*.sock | tr '\n' , | sed 's/,\$//') ECI_OCR_WORKERS=4 /venv/bin/python vast/kl_gate.py /root/gate /root/gate_gpu --jobs 12 2>&1 | tail -n 13" 2>&1 | grep -v -E "Welcome|Have fun"
rm -rf $B/gate_gpu; $SSH $IP $PORT 'cd /root && tar -czf - gate_gpu' 2>/dev/null | tar -xzf - -C $B
if python3 $R/vast/kl_gate_cmp.py "$REF" $B/gate_gpu; then echo "$(date +%T) $LABEL: GATE PASSED ($ID $IP $PORT)"; else echo "$(date +%T) $LABEL: GATE FAILED ($ID $IP $PORT)"; exit 1; fi
