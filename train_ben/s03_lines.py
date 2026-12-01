"""s03_lines.py: Bengali line crops of Assam (S03) Bengali-language parts, labelled from the 2027 text layer.

  python -I train_ben/s03_lines.py --out ~/data/ben-s03 --train 30 --heldout 10 [--ocr-workers 3]

Assam ACs 114-126 (Barak valley) print their rolls in Bengali, in the same ECI layout as West Bengal. The SSR 2027 draft of S03
has a text layer (bucket eci-rolls-ssr-text/hints/S03-2027-DR/<ac>.jsonl.gz, one printed record per voter). The SIR 2026 draft
of the same part is a scan. A 2026 box with the same EPIC gets its line labels from the 2027 text (src 'text27'), so the label
does not come from lbR5. make_lines.label_box makes the lines, with every field treated as flagged (so the 2027 value is used
for every field) and its plausible() rule (an engine read the value, or Levenshtein <= 2 while the CRNNs disagree): a name
that the 2027 roll spells another way is dropped. Age lines are dropped (the age changes between the rolls).
Held-out: AC 117 (ac % 10 == 7). Output: OUT/<split>/labels.jsonl + lines/*.png, OUT/<split>/parts/<ac>_<part>.stats.json.
"""
import argparse, collections, gzip, hashlib, json, os, random, shutil, sys, time, unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_lines as M   # noqa: E402

ACS = range(114, 127)
PDF = 'eci-rolls-all-form/pdf/S03-2026-DR/{ac}/2026-EROLLGEN-S03-{ac}-DraftRoll-Revision1-BEN-{part}-WI.pdf'
HINT = 'eci-rolls-ssr-text/hints/S03-2027-DR/{ac}.jsonl.gz'
ALL = ['name', 'relation_label', 'relation_name', 'house_no', 'age', 'gender', 'epic', 'serial_no']


def hint_index(path):
    """{epic: {'S03-2027-DR': record}} for EPICs printed once in the AC's 2027 text layer."""
    by = collections.defaultdict(list)
    for l in gzip.open(path, 'rt', encoding='utf-8'):
        r = json.loads(l)
        if r.get('epic'): by[r['epic']].append(dict(r, flags=[], roll='S03-2027-DR'))
    return {e: {'S03-2027-DR': v[0]} for e, v in by.items() if len(v) == 1}


def label27(rec, index):
    """make_lines.label_box with every field flagged: the 2027 value labels every line it is plausible for."""
    return [x for x in M.label_box(dict(rec, flags=ALL), index) if x[3] == 'xroll']


def do_part(out, c, ac, part, index, workers):
    split_ = 'heldout' if M.heldout(ac) else 'train'
    pid = f'{ac}_{part}'
    stats = os.path.join(out, split_, 'parts', pid + '.stats.json')
    if os.path.exists(stats): return None
    wd = os.path.join(out, 'work', pid)
    shutil.rmtree(wd, ignore_errors=True)
    for d in ('pdf', 'dump', 'tmp'): os.makedirs(os.path.join(wd, d))
    os.makedirs(os.path.join(out, split_, 'lines'), exist_ok=True)
    st = collections.Counter(); t0 = time.time()
    p = M.get(c, PDF.format(ac=ac, part=part), os.path.join(wd, 'pdf', f'{pid}.pdf'))
    recs, cpu = ([], 0.0) if not p else M.run_engine([('S03-2026-DR', p)], 2026, os.path.join(wd, 'dump'), os.path.join(wd, 'tmp'), workers)[::2]
    rows, seen = [], set()
    for rec in recs:
        if rec.get('not_voter_box'): continue
        st['boxes'] += 1
        st['epic_in_2027' if (rec.get('epic') in index) else 'epic_not_in_2027'] += 1
        for key, field, text, _, reads in label27(rec, index):
            png = os.path.join(wd, 'dump', f"{rec['line_stem']}_{key}.png")
            if not os.path.exists(png): st['no_png'] += 1; continue
            b = open(png, 'rb').read(); md5 = hashlib.md5(b).hexdigest()
            if md5 in seen: continue
            seen.add(md5)
            if any(ch not in M.CHARSET for ch in text): st['off_charset'] += 1; continue
            lid = f"S03-2026-DR_{ac}_{part}_p{rec['page']:02d}_b{rec['box']:02d}_{key}"
            with open(os.path.join(out, split_, 'lines', lid + '.png'), 'wb') as f: f.write(b)
            cr = [norm for e, norm in ((e, M.norm(reads[e])) for e in reads) if e.startswith('crnn')]
            rows.append(dict(img=f'lines/{lid}.png', text=text, field=field, epic=rec.get('epic'), state='S03', ac=ac, part=part,
                             roll='S03-2026-DR', src='text27', reads=reads))
            st[f'{field}_text27'] += 1
            st[f'{field}_lbR5_wrong'] += sum(t != text for t in cr) > 0
    with open(os.path.join(out, split_, 'labels.jsonl'), 'a', encoding='utf-8') as f:
        for x in rows: f.write(json.dumps(x, ensure_ascii=False) + '\n')
    st.update(cpu_s=round(cpu, 1), wall_s=round(time.time() - t0, 1), lines=len(rows))
    os.makedirs(os.path.dirname(stats), exist_ok=True)
    json.dump(st, open(stats, 'w'))
    shutil.rmtree(wd, ignore_errors=True)
    return dict(st)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='~/data/ben-s03'); ap.add_argument('--train', type=int, default=30)
    ap.add_argument('--heldout', type=int, default=10); ap.add_argument('--ocr-workers', type=int, default=3)
    ap.add_argument('--stop-file', default='')
    a = ap.parse_args(); out = os.path.expanduser(a.out); os.makedirs(out, exist_ok=True)
    c = M.s3(); rnd = random.Random(0)
    want = {'train': a.train, 'heldout': a.heldout}
    jobs = []
    for split_ in want:   # parts spread over the ACs: round robin, random part numbers
        acs = [ac for ac in ACS if (split_ == 'heldout') == M.heldout(ac)]
        for i in range(want[split_]):
            jobs.append((acs[i % len(acs)], rnd.randint(1, 200)))
    idx = {}
    for ac, part in jobs:
        if a.stop_file and os.path.exists(a.stop_file): break
        if ac not in idx:
            h = M.get(c, HINT.format(ac=ac), os.path.join(out, f'hint_{ac}.jsonl.gz'))
            idx[ac] = hint_index(h) if h else {}
        st = do_part(out, c, ac, part, idx[ac], a.ocr_workers)
        print(time.strftime('%H:%M:%S'), ac, part, json.dumps(st) if st else 'done before', flush=True)


if __name__ == '__main__':
    main()
