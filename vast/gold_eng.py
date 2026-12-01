"""English gold run on a Vast box (gpu-eng, 2026-11-30): the English gold pages (models2/eng/gold, 2,064 boxes, 24 PDFs) read with a
production English model set, with the eci_ocr command and env that ocr_any_task.run_eci builds for that set (set env, set
arguments, --lang, --stage1 rule; roll year from the file name: 2026 for the gold rolls, 2024 / 2025 for the eng-lowres pages). Output OUT/<TAG>/<pdf>.jsonl, as the job3 / job4 evaluations.

  python gold_eng.py Q.txt OUT [--gpu] [--jobs N] [--workers 2]
Q.txt lines: "TAG SET PDF PAGES HINT" (PDF = basename under /root/gold_eng/pdf, HINT = 'none' or a basename under
/root/gold_eng/hints). --gpu: ECI_CRNN_GPU = the box's sockets (/run/eci/gpu*.sock); without it the CRNNs run on the CPU.
"""
import argparse
import concurrent.futures as cf
import glob
import json
import os
import subprocess
import sys
import time

APP = os.environ.get('ECI_GOLD_APP', '/app')       # the family checkout (a local test sets another one)
sys.path.insert(0, APP)
import hi_common as H  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('queue'); ap.add_argument('out')
ap.add_argument('--gpu', action='store_true'); ap.add_argument('--jobs', type=int, default=8)
ap.add_argument('--workers', type=int, default=2); ap.add_argument('--root', default='/root/gold_eng')
ap.add_argument('--socks', default='/run/eci/gpu*.sock')
a = ap.parse_args()
socks = ','.join(sorted(glob.glob(a.socks)))
if a.gpu and not socks:
    sys.exit(f'no GPU server socket {a.socks}')
lines = [l.split() for l in open(a.queue) if l.strip() and not l.startswith('#')]


def year_of(pdf):
    """Roll year from the file name (2026-EROLLGEN-... gold rolls = 2026; eng-lowres pages 2024-/2025-...), as ocr_any_task."""
    import re
    m = re.match(r'(20\d\d)-', os.path.basename(pdf))
    return int(m.group(1)) if m else 2026


def one(l):
    tag, name, pdf, pages, hint = l
    ms = H.MODEL_SETS[name]
    dirs = H.model_dirs(name)
    pdf = os.path.join(a.root, 'pdf', pdf)
    d = os.path.join(a.out, tag); os.makedirs(d, exist_ok=True)
    out = os.path.join(d, os.path.basename(pdf) + '.jsonl')
    env = {k: v for k, v in os.environ.items() if not k.startswith('ECI_')}
    env.update(H.set_env(ms))
    if a.gpu:
        env['ECI_CRNN_GPU'] = socks
    cmd = [sys.executable, os.path.join(APP, 'eciocr/prod/eci_ocr.py'), pdf, '--out', out, '--workers', str(a.workers), '--ort-threads', '1',
           '--quiet', '--roll-year', str(year_of(pdf)), '--pages', pages]
    if hint != 'none':
        cmd += ['--hint-2027', os.path.join(a.root, 'hints', hint), '--stage1', str(H.set_stage1(ms, True))]
    elif H.set_stage1(ms, False):
        cmd += ['--stage1', str(H.set_stage1(ms, False))]
    cmd += ['--lang', H.set_lang(ms)] + H.set_args(ms)
    for x in dirs:
        cmd += ['--crnn', x]
    t = time.time()
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode:
        return tag, pdf, None, (r.stdout[-300:] + r.stderr[-600:])
    s = json.load(open(out + '.summary.json'))
    return tag, pdf, sum(p.get('voter_pages', 0) for p in s['pdfs']), round(time.time() - t, 1)


t0 = time.time(); vp = bad = 0
with cf.ThreadPoolExecutor(a.jobs) as ex:
    for tag, pdf, n, info in ex.map(one, lines):
        if n is None:
            bad += 1; print('FAILED', tag, pdf, info, flush=True)
        else:
            vp += n
print(json.dumps({'pdf_runs': len(lines), 'failed': bad, 'voter_pages': vp, 'wall_s': round(time.time() - t0, 1), 'gpu': a.gpu}))
sys.exit(1 if bad else 0)
