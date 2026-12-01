"""Hub workers on one Vast GPU box (2026-11-28): SLOTS copies of ocr_any_task.py (the task the runners ran), each with WORKERS OCR
processes, all CRNNs on the box's gpu_crnn servers (/run/eci/gpu*.sock). Like modal_ocr.py's slot(): a copy that finds no work
twice in a row stops; the script ends when all copies stopped or after HOURS.

  nohup /venv/bin/python /app/vast/workers.py --project eci-rolls-hi-ocr --slots 32 --workers 4 --hours 20 > /root/workers.log 2>&1 &
Needs /root/hub.env (SCRAPE_HUB_URL, SCRAPE_HUB_TOKEN; 0600, from vast/launch.sh). Stop: kill the pid in /root/workers.pid
(claimed items are freed by the hub's stale rule).
"""
import argparse
import glob
import os
import socket
import subprocess
import sys
import threading
import time

ap = argparse.ArgumentParser()
ap.add_argument('--project', default='eci-rolls-hi-ocr')
ap.add_argument('--slots', type=int, default=32)
ap.add_argument('--workers', type=int, default=4)
ap.add_argument('--hours', type=float, default=20)
ap.add_argument('--cpu', action='store_true', help='CRNNs on the CPU (box_setup_cpu.sh, no GPU server; kl-final 2026-12-01)')
ap.add_argument('--slice', default='0/1', help='JOB_INDEX/TOTAL_JOBS of the runs (kl-final: 500/1000 = partition ids 1000 x K + 500)')
ap.add_argument('--no-steal', action='store_true', help='ECI_CLAIM_STEAL=0: only the slice, no other items, no failed items')
ap.add_argument('--task', default='ocr_any_task.py', help='task script (kl-final: parquet_any_task.py for the parquet-any items)')
a = ap.parse_args()
open('/root/workers.pid', 'w').write(str(os.getpid()))
env0 = dict(l.strip().split('=', 1) for l in open('/root/hub.env') if '=' in l)
socks = ','.join(sorted(glob.glob('/run/eci/gpu*.sock')))
if a.cpu:
    socks = ''
elif not socks:
    sys.exit('no GPU server socket in /run/eci (run box_setup.sh)')
host = (os.environ.get('VAST_CONTAINERLABEL') or socket.gethostname())[-16:]
end = time.time() + a.hours * 3600
stats = {'runs': 0, 'fails': 0}


def slot(j):
    empty = fails = 0
    while time.time() < end and empty < 2:
        env = dict(os.environ, PYTHONUNBUFFERED='1', SCRAPE_POOL_PROJECT=a.project, **env0,
                   SCRAPE_MAX_HOURS=f"{max(0.05, min(1.0, (end - time.time()) / 3600)):.3f}",
                   SCRAPE_JOB_INDEX=a.slice.split('/')[0], SCRAPE_TOTAL_JOBS=a.slice.split('/')[1], ECI_OCR_WORKERS=str(a.workers),
                   **({'ECI_CLAIM_STEAL': '0'} if a.no_steal else {}),
                   **({'ECI_HINTS_CACHE': '/root/hints_cache', 'ECI_DL_TRIES': '10'} if a.cpu else {}), **({'ECI_CRNN_GPU': socks} if socks else {}),
                   SCRAPE_RUN_ID=f'vast-{host}-{j}-{int(time.time())}')
        t = time.time()
        r = subprocess.run([sys.executable, a.task], cwd='/app', env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        stats['runs'] += 1
        if r.returncode:
            # 2026-11-30: a failed run (e.g. hub unreachable, HTTP 530 for 40 min) is NOT 'no work': wait and try again. Before,
            # two quick failures stopped the slot for good, and every box stood idle after the hub came back.
            stats['fails'] += 1; fails += 1
            print(f'slot {j}: ocr_any_task exit {r.returncode}: {r.stdout[-400:]}', flush=True)
            time.sleep(min(300, 30 * fails))
            continue
        fails = 0
        empty = empty + 1 if time.time() - t < 120 else 0      # a run that ends at once (and well) found no work
        if empty:
            time.sleep(60)


ts = [threading.Thread(target=slot, args=(j,), daemon=True) for j in range(a.slots)]
for i, t in enumerate(ts):
    t.start()
    time.sleep(0.5)        # spread the first claims
while any(t.is_alive() for t in ts):
    time.sleep(60)
    print(time.strftime('%H:%M'), stats, flush=True)
print('all slots stopped', stats, flush=True)
