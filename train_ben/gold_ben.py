"""Hand-checked Bengali box set from the held-out gold candidates (make_lines.py), and its score.

  sheets  CAND_DIR PDF_DIR OUT  -> OUT/sheet_NNN.png (8 boxes) + OUT/sheet_NNN.json (the values to check)
  merge   SHEETS OUT.jsonl CHECK.jsonl... -> gold jsonl (fixes applied; unsure fields are not scored)
  score   GOLD.jsonl RUN_DIR   -> record %, unflagged %, flagged %, silent errors of a run (eci_ocr .jsonl.gz per PDF)
"""
import glob, gzip, json, os, re, sys, unicodedata
import cv2, numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'eciocr', 'prod'))
FIELDS = ['code', 'serial_no', 'epic', 'name', 'relation_label', 'relation_name', 'house_no', 'age', 'gender']
PER = 8


def candidates(cand_dir):
    rows = [json.loads(l) for f in sorted(glob.glob(os.path.join(cand_dir, '*.jsonl'))) for l in open(f, encoding='utf-8') if l.strip()]
    return sorted(rows, key=lambda r: (r['pdf'], r['page'], r['box']))


def sheets(cand_dir, pdf_dir, out):
    import eci_ocr as E
    os.makedirs(out, exist_ok=True)
    rows = candidates(cand_dir)
    for s in range(0, len(rows), PER):
        ims, vals = [], []
        for i, r in enumerate(rows[s:s + PER]):
            g = E.page_gray(os.path.join(pdf_dir, r['pdf']), r['page'] - 1)   # record pages are 1-based
            x, y, w, h = r['bbox']
            c = cv2.resize(g[y:y + h, x:x + w], None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)
            c = cv2.copyMakeBorder(c, 34, 6, 6, 6, cv2.BORDER_CONSTANT, value=255)
            cv2.putText(c, f'#{s + i}', (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)
            ims.append(c)
            vals.append(dict(idx=s + i, **{k: r.get(k, '') for k in FIELDS}))
        W = max(im.shape[1] for im in ims)
        sheet = np.vstack([cv2.copyMakeBorder(im, 0, 4, 0, W - im.shape[1], cv2.BORDER_CONSTANT, value=128) for im in ims])
        n = s // PER
        cv2.imwrite(os.path.join(out, f'sheet_{n:03d}.png'), sheet)
        json.dump(vals, open(os.path.join(out, f'sheet_{n:03d}.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
    json.dump(rows, open(os.path.join(out, 'candidates.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    print(len(rows), 'boxes,', (len(rows) + PER - 1) // PER, 'sheets in', out)


def merge(sheets_dir, out, *checks):
    """candidates.json + check files ({"idx", "fix": {field: value}, "unsure": [field]}) -> gold jsonl.
    A 'code' fix that names a stamp (UNDER ADJUDICATION / DELETED) becomes stamp=true: the engine has no code for it in S25."""
    rows = json.load(open(os.path.join(sheets_dir, 'candidates.json'), encoding='utf-8'))
    seen = set()
    for c in checks:
        for l in open(c, encoding='utf-8'):
            if not l.strip(): continue
            j = json.loads(l); r = rows[j['idx']]; seen.add(j['idx'])
            fix = dict(j.get('fix') or {})
            code = fix.pop('code', None)
            if code is not None and re.search(r'ADJUDICATION|DELETED', code.upper()): r['stamp'] = True
            elif code is not None: fix['code'] = code
            r.update(fix); r['fixed'] = sorted(fix); r['unsure'] = j.get('unsure') or []
    assert len(seen) == len(rows), f'checked {len(seen)} of {len(rows)} boxes'
    with open(out, 'w', encoding='utf-8') as f:
        for r in rows:
            r.pop('flags', None)   # the lbR5 flags of the candidate, not part of the gold
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(len(rows), 'gold boxes,', sum(bool(r['fixed']) for r in rows), 'with a fix,', sum(bool(r['unsure']) for r in rows), 'with unsure fields')


def norm(v):
    s = unicodedata.normalize('NFC', str(v or '')).replace('‌', '').replace('‍', '')
    return ' '.join(s.split())


def run_records(run_dir):
    """{(pdf, page, box): record} from eci_ocr outputs (*.jsonl or *.jsonl.gz) under run_dir."""
    out = {}
    for f in glob.glob(os.path.join(run_dir, '**', '*.jsonl*'), recursive=True):
        op = gzip.open if f.endswith('.gz') else open
        for l in op(f, 'rt', encoding='utf-8'):
            r = json.loads(l)
            if 'page' in r and 'box' in r:
                out[(os.path.basename(r.get('pdf') or r.get('source') or ''), r['page'], r['box'])] = r
    return out


def score(gold_path, run_dir):
    gold = [json.loads(l) for l in open(gold_path, encoding='utf-8') if l.strip()]
    recs = run_records(run_dir)
    n = ok = unfl = unfl_ok = flagged = silent = missing = 0
    bad_fields = {}
    for g in gold:
        r = recs.get((g['pdf'], g['page'], g['box']))
        if r is None:
            missing += 1; continue
        n += 1
        wrong = [k for k in FIELDS if k not in g.get('unsure', []) and norm(r.get(k)) != norm(g.get(k))]
        fl = bool(r.get('flags'))
        ok += not wrong; flagged += fl
        if not fl:
            unfl += 1; unfl_ok += not wrong; silent += bool(wrong)
        for k in wrong: bad_fields[k] = bad_fields.get(k, 0) + 1
    pct = lambda a, b: round(100 * a / b, 2) if b else None
    res = dict(boxes=n, missing=missing, record_pct=pct(ok, n), unflagged_pct=pct(unfl_ok, unfl), flagged_pct=pct(flagged, n),
               silent=silent, wrong_fields=bad_fields)
    print(json.dumps(res, ensure_ascii=False))
    return res


if __name__ == '__main__':
    cmd, *a = sys.argv[1:]
    {'sheets': sheets, 'merge': merge, 'score': score}[cmd](*a)
