"""run_set.py REPO SET OUTDIR PDF... [--sets FILE] [--models DIR] [--workers N] [--jobs J] [--dump] [--env K=V ...]
Run eci_ocr of REPO with model set SET (REPO/model_sets.json, or --sets FILE with extra candidate sets) on each PDF, as
ocr_any_task.run_eci does for one PDF without hints and without draft records (roll year from the file name, --lang ENG,
the set's args, --stage1 of the set). Output OUTDIR/<pdf>.jsonl (+ .summary.json). --dump: ECI_LINE_DUMP=OUTDIR/lines/<pdf>/.
--models DIR: CRNN dirs are DIR/<model> (default REPO/models). Extra --env K=V switches override the set's env (rule tests)."""
import argparse, concurrent.futures as cf, json, os, re, subprocess, sys, time
ap = argparse.ArgumentParser()
ap.add_argument('repo'); ap.add_argument('set'); ap.add_argument('outdir'); ap.add_argument('pdfs', nargs='+')
ap.add_argument('--sets', default=''); ap.add_argument('--models', default='')
ap.add_argument('--workers', type=int, default=4); ap.add_argument('--jobs', type=int, default=1)
ap.add_argument('--dump', action='store_true'); ap.add_argument('--env', action='append', default=[])
ap.add_argument('--draft', default='', help='DIR with draft-roll outputs: a FinalRoll PDF gets --draft-records DIR/<DraftRoll name>.jsonl if it exists')
a = ap.parse_args()
sys.path.insert(0, a.repo)
import hi_common as H   # noqa: E402
sets = json.load(open(os.path.join(a.repo, 'model_sets.json')))
if a.sets: sets.update(json.load(open(a.sets)))
ms = sets[a.set]
mdir = a.models or os.path.join(a.repo, 'models')
env = {k: v for k, v in os.environ.items() if not k.startswith('ECI_')}
env.update(H.set_env(ms))
for kv in a.env:
    k, v = kv.split('=', 1); env[k] = v
os.makedirs(a.outdir, exist_ok=True)


def one(pdf):
    base = os.path.basename(pdf).split('__')[-1]
    o = os.path.join(a.outdir, base[:-4] + '.jsonl')
    if os.path.exists(o + '.summary.json'): return base, 'exists', 0
    year = int(re.match(r'(\d{4})-', base).group(1))
    cmd = [sys.executable, os.path.join(a.repo, 'eciocr', 'prod', 'eci_ocr.py'), pdf, '--out', o, '--workers', str(a.workers),
           '--ort-threads', '1', '--quiet', '--roll-year', str(year), '--lang', H.set_lang(ms)] + H.set_args(ms)
    s1 = H.set_stage1(ms, False)
    if s1: cmd += ['--stage1', str(s1)]
    if a.draft and 'FinalRoll' in base and ms.get('draft_records'):
        d = os.path.join(a.draft, base.replace('FinalRoll', 'DraftRoll').replace('-FC-', '-')[:-4] + '.jsonl')
        if os.path.exists(d): cmd += ['--draft-records', d]
    for m in ms['models']: cmd += ['--crnn', os.path.join(mdir, m)]
    e = dict(env)
    if a.dump:
        d = os.path.join(a.outdir, 'lines', base[:-4]); os.makedirs(d, exist_ok=True); e['ECI_LINE_DUMP'] = d
    t = time.time()
    p = subprocess.run(cmd, env=e, capture_output=True, text=True)
    if p.returncode: return base, 'FAILED ' + p.stderr[-400:], 0
    return base, 'ok', round(time.time() - t, 1)


with cf.ThreadPoolExecutor(a.jobs) as ex:
    for b, st, t in ex.map(one, a.pdfs):
        print(b, st, t, flush=True)
