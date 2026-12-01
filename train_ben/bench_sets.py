"""bench_sets.py: run a model set (or a variant of it) on the gold PDFs through the production route and score it.

  python train_ben/bench_sets.py GOLD.jsonl PDF_DIR OUT NAME [--base lbR5] [--stage1-nohint] [--models DIR,DIR] [--env K=V] [--workers 4]

The run is ocr_any_task.run_eci (no hints, as production runs S25), one PDF at a time. --models replaces the set's CRNN dirs
(a candidate that is not in model_sets.json yet); --stage1-nohint adds "stage1_nohint": true. Output: OUT/NAME/recs.jsonl.gz
(records + 'pdf'), OUT/NAME/score.json (gold_ben.score).
"""
import argparse, copy, gzip, json, os, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO); sys.path.insert(0, HERE)
import gold_ben   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('gold'); ap.add_argument('pdf_dir'); ap.add_argument('out'); ap.add_argument('name')
    ap.add_argument('--base', default='lbR5'); ap.add_argument('--stage1-nohint', action='store_true')
    ap.add_argument('--models', default=''); ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--env', action='append', default=[], help='K=V added to the set env (a switch under test)')
    a = ap.parse_args()
    os.environ['ECI_OCR_WORKERS'] = str(a.workers)
    import ocr_any_task as T, hi_common as H
    T.WORKERS = a.workers
    ms = copy.deepcopy(H.load_model_sets()[a.base])
    if a.stage1_nohint: ms['stage1_nohint'] = True
    for kv in a.env:
        k, v = kv.split('=', 1); ms['env'][k] = v
    dirs = [os.path.abspath(d) for d in a.models.split(',')] if a.models else H.model_dirs(a.base)
    gold = [json.loads(l) for l in open(a.gold, encoding='utf-8') if l.strip()]
    pdfs = sorted({(g['roll'], g['pdf']) for g in gold})
    od = os.path.join(a.out, a.name); os.makedirs(od, exist_ok=True)
    cpu_all, t0 = 0.0, time.time()
    with gzip.open(os.path.join(od, 'recs.jsonl.gz'), 'wt', encoding='utf-8') as f:
        for roll, pdf in pdfs:
            with tempfile.TemporaryDirectory() as tmp:
                recs, _, cpu = T.run_eci([(roll, os.path.join(a.pdf_dir, pdf))], None, ms, dirs, int(roll.split('-')[1]), tmp)
            cpu_all += cpu
            for r in recs: f.write(json.dumps(dict(r, pdf=pdf), ensure_ascii=False) + '\n')
            print(time.strftime('%H:%M:%S'), a.name, pdf, len(recs), round(cpu, 1), flush=True)
    res = gold_ben.score(a.gold, od)
    res.update(name=a.name, base=a.base, stage1_nohint=a.stage1_nohint, env=a.env, models=dirs, cpu_s=round(cpu_all, 1), wall_s=round(time.time() - t0, 1))
    json.dump(res, open(os.path.join(od, 'score.json'), 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
