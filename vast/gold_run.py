"""Gold-set and speed runs on a Vast box (2026-11-28). Same command and env as formocr_eval.py (models2/formocr/gold) on Modal.

  python gold_run.py Q.txt OUT --jobs N [--gpu] [--all-pages] [--workers 2]
Q.txt lines: "TAG PDF PAGES HINT ROLLYEAR PAIR CODE M1..M4 ENV:K=V..." (formocr_eval format); PDF = /root/gold/pdf/<basename>,
HINT = /root/gold/<name>, '/e/models' -> /app/models. --gpu sets ECI_CRNN_GPU to the box's sockets. --all-pages: every page
(speed run). Prints wall time, voter pages and pages per second; OUT/<TAG>/<pdf>.jsonl as on Modal.
"""
import argparse
import concurrent.futures as cf
import glob
import json
import os
import subprocess
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument('queue'); ap.add_argument('out')
ap.add_argument('--jobs', type=int, default=8); ap.add_argument('--workers', type=int, default=2)
ap.add_argument('--gpu', action='store_true'); ap.add_argument('--all-pages', action='store_true')
ap.add_argument('--repeat', type=int, default=1)
ap.add_argument('--env', action='append', default=[], help='extra K=V for eci_ocr (test switches)')
a = ap.parse_args()
socks = ','.join(sorted(glob.glob('/run/eci/gpu*.sock')))
if a.gpu and not socks:
    sys.exit('no GPU server socket in /run/eci')
lines = [l.split() for l in open(a.queue) if l.strip() and not l.startswith('#')] * a.repeat


def one(k_l):
    k, l = k_l
    tag, pdf, pages, hint, ry, pair, code, *models = l
    pdf = '/root/gold/pdf/' + os.path.basename(pdf)
    d = os.path.join(a.out, tag); os.makedirs(d, exist_ok=True)
    out = os.path.join(d, os.path.basename(pdf) + ('' if a.repeat == 1 else f'.{k}') + '.jsonl')
    cmd = [sys.executable, '/app/eciocr/prod/eci_ocr.py', pdf, '--out', out, '--hint-2027', '/root/gold/' + hint, '--roll-year', ry,
           '--stage1', '1', '--workers', str(a.workers), '--ort-threads', '1', '--quiet']
    if pages != 'all' and not a.all_pages:
        cmd += ['--pages', pages]
    env = {k_: v for k_, v in os.environ.items() if not k_.startswith('ECI_')}
    env.update(ECI_EPIC_PAIR=pair, ECI_CODE_CRNN=code)
    for m in models:
        if m.startswith('ENV:'):
            kk, v = m[4:].split('=', 1); env[kk] = v.replace('/e/models', '/app/models')
        else:
            cmd += ['--crnn', '/app/models/' + m]
    if a.gpu:
        env['ECI_CRNN_GPU'] = socks
    for kv in a.env:
        kk, v = kv.split('=', 1); env[kk] = v
    t = time.time()
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode:
        return tag, pdf, None, r.stdout[-300:] + r.stderr[-600:]
    s = json.load(open(out + '.summary.json'))
    return tag, pdf, sum(p.get('voter_pages', 0) for p in s['pdfs']), round(time.time() - t, 1)


t0 = time.time(); vp = 0; bad = 0
with cf.ThreadPoolExecutor(a.jobs) as ex:
    for tag, pdf, n, info in ex.map(one, enumerate(lines)):
        if n is None:
            bad += 1; print('FAILED', tag, pdf, info, flush=True)
        else:
            vp += n
wall = time.time() - t0
print(json.dumps({'pdf_runs': len(lines), 'failed': bad, 'voter_pages': vp, 'wall_s': round(wall, 1),
                  'pages_per_s': round(vp / wall, 2), 'jobs': a.jobs, 'workers': a.workers, 'gpu': a.gpu, 'cpus': os.cpu_count()}))
