"""make_lines.py: Bengali line crops of West Bengal (S25) rolls + labels, for a CRNN-CTC line reader.

  python -I train_ben/make_lines.py run  --out ~/data/ben-lines [--jobs 2] [--ocr-workers 3] [--train 400000] [--heldout 20000]
  python -I train_ben/make_lines.py pack --out ~/data/ben-lines

run: one item = one part of one AC in one roll group (2026 = SIR draft + final, 2025 = SSR draft + final). The item's PDFs are run
through the production engine exactly as production runs them (ocr_any_task.run_eci, model set lbR5) with eci_ocr's opt-in hook
ECI_LINE_DUMP (eci_ocr.py ~line 1545): every line crop as PNG (the crop the CRNN gets before its pad + height-48 resize) and every
engine's raw line text. Labels (label_box): line text = CRNN majority read with the value part replaced by the confirmed value.
  agree  the field is unflagged in this record (all engines agreed); kept 1 in 4 (name, relation) or 1 in 8 (house, age, epic, serial)
  xroll  the field is flagged here, the same EPIC is unflagged in another S25 roll (2026 DR / FIR, 2025 DR / FIR of the same
         AC + part; age: same year only) with value V, and V is plausible (an engine read V, or Levenshtein(label, majority
         read) <= 2 while the two CRNNs disagree: when they agree on another text, the other roll printed another spelling); all kept
Everything else is dropped; boxes with code Q, stamps or wrap lines give xroll lines only. Pixel-identical crops (draft and
final often share them) are written once. Held-out ACs: ac % 10 == 7. Items are done in rounds over all ACs (resumable: an item
with OUT/<split>/parts/<item>.jsonl is done). Big files stay in OUT (outside git); PDFs are deleted after use, except the PDFs of
the gold candidates (held-out boxes for a hand-checked set, OUT/gold_pdfs).
pack: OUT/<split>/labels.jsonl (+ lines/*.png) -> OUT/ben_train.tar, OUT/ben_heldout.tar, OUT/stats.json, OUT/heldout_boxes.jsonl.
Bucket keys come from the environment (~/.config/s1d/eci-rolls.env, AWS_ENDPOINT_URL); they are never printed."""
import argparse, collections, concurrent.futures as cf, gzip, hashlib, json, os, random, re, shutil, sys, tarfile, time, unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'eciocr', 'ocr'))
from parse_ben import BEN_DIG, COLON, box_roles, norm   # noqa: E402
from rapidfuzz.distance import Levenshtein   # noqa: E402

BUCKET = 'eci-rolls'
OCR = 'eci-rolls-all-ocr/ocr/S25/BEN/'
GROUPS = {
    '2026': dict(rolls=('S25-2026-DR', 'S25-2026-FIR'), ocr=OCR + '{ac}/{part}.jsonl.gz',
                 pdf='eci-rolls-all-cdn/pdf/{roll}/{ac}/2026-EROLLGEN-S25-{ac}-SIR-{kind}Roll-Revision1-BEN-{part}-WI.pdf'),
    '2025': dict(rolls=('S25-2025-DR', 'S25-2025-FIR'), ocr=OCR + 'S25-2025-SSR/{ac}/{part}.jsonl.gz',
                 pdf='eci-rolls-all-form/pdf/{roll}/{ac}/2025-EROLLGEN-S25-{ac}-{kind}Roll-Revision1-BEN-{part}-WI.pdf'),
}
ROLE_FIELDS = {'name': ('name',), 'rel': ('relation_label', 'relation_name'), 'house': ('house_no',), 'age': ('age', 'gender'),
               'epic': ('epic',), 'serial': ('serial_no',)}
FIELD = {'name': 'name', 'rel': 'relation', 'house': 'house', 'age': 'age', 'epic': 'epic', 'serial': 'serial'}
RATE = {'name': 4, 'relation': 4, 'house': 8, 'age': 8, 'epic': 8, 'serial': 8}   # agree lines: keep 1 in RATE
VALUE = {'name': 'name', 'rel': 'relation_name', 'house': 'house_no', 'epic': 'epic', 'serial': 'serial_no'}
NORMAL = ['name', 'rel', 'house', 'age']
AGE_RE = re.compile(r'^(\S+\s*[:;ঃ]\s*)([0-9০-৯]{1,3})(\s+\S+\s*[:;ঃ]\s*)(\S.*)$')
TO_BEN = str.maketrans('0123456789', '০১২৩৪৫৬৭৮৯')
CHARSET = set(json.load(open(os.path.join(REPO, 'models', 'lang_ben_r5_half_i8', 'charset.json'), encoding='utf-8')))


def heldout(ac): return ac % 10 == 7


# ---------------------------------------------------------------- pure labelling

def split(t):
    """'নাম : রাম' -> ('নাম : ', 'রাম'); no colon in the first 18 characters -> (None, None)."""
    m = COLON.search(t)
    if not m or m.start() > 18: return None, None
    j = m.end()
    while j < len(t) and t[j] == ' ': j += 1
    return t[:j], t[j:]


def line_text(role, read, v):
    """One engine's normalised read of a crop + the confirmed values v of its fields -> the label text, or None."""
    if role == 'epic': return v['epic']
    if role == 'serial':   # the cell holds only the number: keep the printed digits when they are the confirmed value
        return read if read and read.translate(BEN_DIG) == v['serial_no'] else None
    if role == 'age':
        m = AGE_RE.match(read)
        if not m: return None
        age = v['age'].translate(TO_BEN) if m.group(2).translate(BEN_DIG) != m.group(2) else v['age']
        return m.group(1) + age + m.group(3) + v['gender']
    pre, _ = split(read)
    if pre is None: return None
    if role == 'rel' and norm(pre).rstrip(' :;ঃ') != v['relation_label']: return None
    return pre + v[VALUE[role]]


def plausible(text, role, v, maj, reads, crnn):
    """xroll rule: some engine read the value exactly, or the label is within Levenshtein 2 of the CRNN majority read while the
    CRNNs do not agree with each other. CRNNs that agree on another text mostly see another print (the other roll prints a
    corrected or different spelling: 'নিমল' here, 'নির্মল' there), so the other roll's value is then not this crop's text."""
    val = v.get(VALUE.get(role, ''), '')
    if any(text == r for r in reads) or (val and any(split(r)[1] == val for r in reads)): return True   # value part, not a substring
    return len(set(crnn)) > 1 and Levenshtein.distance(text, maj) <= 2


def other_values(index, epic, roll):
    """index: {epic: {roll: production record}} (records whose EPIC is unflagged and unique in their roll). -> {field: V} of the
    fields that are unflagged in another roll than `roll`, where those rolls do not disagree. Age only from a roll of the same year."""
    vals = collections.defaultdict(set)
    year = (roll or '').split('-')[1:2]
    for r2, o in (index.get(epic) or {}).items():
        if r2 == roll: continue
        for f in ('name', 'relation_label', 'relation_name', 'house_no', 'age', 'gender', 'epic'):
            if f == 'age' and r2.split('-')[1:2] != year: continue   # the age changes from one roll year to the next
            if f not in (o.get('flags') or []) and o.get(f): vals[f].add(o[f])
    return {f: s.pop() for f, s in vals.items() if len(s) == 1}


def crnn_names(rec):
    return [n for n in (rec.get('line_reads') or {}) if n.startswith('crnn')]


def resolve_epic(rec, index):
    """The voter's EPIC: this record's (unflagged) EPIC, or, for a flagged EPIC, the one EPIC read by an engine here that another
    roll has unflagged with a name close to this box's name (xroll). -> (epic, src) or (None, None)."""
    if 'epic' not in (rec.get('flags') or []): return (rec['epic'], 'agree') if rec.get('epic') else (None, None)
    lr = rec.get('line_reads') or {}
    cands = {re.sub(r'\s+', '', (v.get('epic') or '').upper()) for v in lr.values()} | {rec.get('epic') or ''}
    hit = []
    for c in cands:
        ov = other_values(index, c, rec.get('roll'))
        if c and ov.get('epic') == c and ov.get('name') and Levenshtein.distance(ov['name'], rec.get('name') or '') <= 2: hit.append(c)
    return (hit[0], 'xroll') if len(hit) == 1 else (None, None)


def label_box(rec, index):
    """rec: this roll's engine record (line_reads, flags, field values, code, roll). index: see other_values.
    -> [(crop_key, field, text, src, reads)]: every line the rules allow; the caller samples the agree lines."""
    if rec.get('not_voter_box'): return []
    lr = rec.get('line_reads') or {}
    cn = crnn_names(rec)
    if not cn: return []
    flags = set(rec.get('flags') or [])
    epic, esrc = resolve_epic(rec, index)
    other = other_values(index, epic, rec.get('roll')) if epic else {}
    n = sum(1 for k in lr[cn[0]] if re.fullmatch(r'line\d+', k))
    roles = box_roles([lr[e] for e in lr], n)
    normal = n == 4 and roles == NORMAL and rec.get('code') != 'Q' and not rec.get('stampbox')
    crops = [(f'line{i}', r) for i, r in enumerate(roles) if r in NORMAL and (i + 1 == n or roles[i + 1] is not None)]
    crops += [('epic', 'epic'), ('serial', 'serial')]
    out = []
    for key, role in crops:
        fs = ROLE_FIELDS[role]
        if role == 'epic':
            if not epic: continue
            v, src = {'epic': epic}, esrc
        else:
            v, src = {}, 'agree'
            for f in fs:
                if f not in flags and rec.get(f): v[f] = rec[f]
                elif role != 'serial' and other.get(f): v[f], src = other[f], 'xroll'
            if len(v) < len(fs): continue
        if src == 'agree' and not normal: continue
        reads = {e: norm(lr[e].get(key, '')) for e in lr if key in lr[e]}
        cr = [reads[e] for e in cn if e in reads]
        if not cr: continue
        order = [t for t, _ in collections.Counter(cr).most_common()]   # majority first; a tie keeps engine order
        maj = order[0]
        text = next((t for t in (line_text(role, r, v) for r in order) if t), None)
        if not text: continue
        if src == 'xroll' and not plausible(text, role, v, maj, list(reads.values()), cr): continue
        out.append((key, FIELD[role], unicodedata.normalize('NFC', text), src, {e: lr[e].get(key, '') for e in lr if key in lr[e]}))
    return out


def keep_agree(md5, field):
    """Deterministic 1-in-RATE sample by crop hash (a crop shared by draft and final gets the same decision)."""
    return int(md5[:8], 16) % RATE[field] == 0


# ---------------------------------------------------------------- bucket, engine

def s3():
    import boto3
    return boto3.client('s3', endpoint_url=os.environ['AWS_ENDPOINT_URL'])


def get(c, key, dest):
    try:
        c.download_file(BUCKET, key, dest); return dest
    except Exception as e:   # noqa: BLE001  (missing key = 404 ClientError)
        if '404' in str(e) or 'Not Found' in str(e): return None
        raise


def load_recs(path):
    return [json.loads(l) for l in gzip.open(path, 'rt', encoding='utf-8') if l.strip()] if path else []


def build_index(recs):
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in recs:
        if not r.get('not_voter_box') and r.get('epic') and 'epic' not in (r.get('flags') or []): by[r['epic']][r['roll']].append(r)
    return {e: {roll: v[0] for roll, v in d.items() if len(v) == 1} for e, d in by.items()}


def run_engine(pdfs, year, dump, tmp, workers):
    os.environ['ECI_OCR_WORKERS'] = str(workers)
    import ocr_any_task as T, hi_common as H
    if not getattr(T, '_dump_wrapped', False):   # run_eci drops ECI_* from its env: add the dump hook to the eci_ocr runs only
        run0 = T._run
        T._run = lambda cmd, env, timeout=3600: run0(cmd, dict(env, ECI_LINE_DUMP=os.environ['_BEN_DUMP']), timeout)
        T._dump_wrapped = True
    os.environ['_BEN_DUMP'] = dump
    T.WORKERS = workers
    ms = H.load_model_sets()['lbR5']
    return T.run_eci(pdfs, None, ms, H.model_dirs('lbR5'), year, tmp)


def item_id(g, ac, part): return f'{g}_{ac}_{part}'


def process_item(out, g, ac, part, workers):
    split_ = 'heldout' if heldout(ac) else 'train'
    iid = item_id(g, ac, part)
    done = os.path.join(out, split_, 'parts', iid + '.jsonl')
    if os.path.exists(done): return iid, None
    wd = os.path.join(out, 'work', iid)
    shutil.rmtree(wd, ignore_errors=True)
    for d in ('pdf', 'dump', 'tmp', 'ocr'): os.makedirs(os.path.join(wd, d))
    os.makedirs(os.path.join(out, split_, 'lines'), exist_ok=True)
    st = collections.Counter()
    t0 = time.time()
    c = s3()
    prod = []
    for g2, G in GROUPS.items():
        prod += load_recs(get(c, G['ocr'].format(ac=ac, part=part), os.path.join(wd, 'ocr', g2 + '.jsonl.gz')))
    index = build_index(prod)
    G = GROUPS[g]; pdfs = []
    for roll, kind in zip(G['rolls'], ('Draft', 'Final')):
        key = G['pdf'].format(roll=roll, ac=ac, kind=kind, part=part)
        p = get(c, key, os.path.join(wd, 'pdf', os.path.basename(key)))
        if p: pdfs.append((roll, p, key))
    if not pdfs:
        st['no_pdf'] += 1; recs, cpu = [], 0.0
    else:
        recs, _, cpu = run_engine([(r, p) for r, p, _ in pdfs], int(g), os.path.join(wd, 'dump'), os.path.join(wd, 'tmp'), workers)
    keys = {r: k for r, _, k in pdfs}
    pnow = {(r['roll'], r['page'], r['box']): r for r in prod}
    seen, rows = set(), []
    for rec in recs:
        if rec.get('not_voter_box'): continue
        st['boxes'] += 1
        pr = pnow.get((rec['roll'], rec['page'], rec['box']))
        st['prod_same_flags' if pr is not None and pr.get('flags') == rec.get('flags') else 'prod_other_flags'] += 1
        for key, field, text, src, reads in label_box(rec, index):
            png = os.path.join(wd, 'dump', f"{rec['line_stem']}_{key}.png")
            if not os.path.exists(png): st['no_png'] += 1; continue
            b = open(png, 'rb').read(); md5 = hashlib.md5(b).hexdigest()
            if md5 in seen: st['dup_crop'] += 1; continue
            seen.add(md5)
            if src == 'agree' and not keep_agree(md5, field): st[f'agree_skipped_{field}'] += 1; continue
            bad = sorted({ch for ch in text if ch not in CHARSET})
            if bad:
                st['off_charset'] += 1
                for ch in bad: st['off_char_U+%04X' % ord(ch)] += 1
                continue
            lid = f"{rec['roll']}_{ac}_{part}_p{rec['page']:02d}_b{rec['box']:02d}_{key}"
            with open(os.path.join(out, split_, 'lines', lid + '.png'), 'wb') as f: f.write(b)
            rows.append(dict(img=f'lines/{lid}.png', text=text, field=field, epic=rec.get('epic'), state='S25', ac=ac, part=part,
                             roll=rec['roll'], src=src, reads=reads))
            st[f'{field}_{src}'] += 1
    gold = []
    if split_ == 'heldout' and recs:   # gold candidates: 20 boxes of one PDF of every held-out item (pack keeps 400)
        rnd = random.Random(iid)
        roll = rnd.choice(sorted(keys))
        vb = [r for r in recs if r['roll'] == roll and not r.get('not_voter_box')]
        for r in rnd.sample(vb, min(20, len(vb))):
            gold.append(dict(pdf_key=keys[roll], pdf=os.path.basename(keys[roll]), roll=roll, ac=ac, part=part, page=r['page'],
                             box=r['box'], bbox=r['bbox'], **{f: r.get(f) for f in ('code', 'serial_no', 'epic', 'name', 'relation_label',
                             'relation_name', 'house_no', 'age', 'gender', 'flags')}))
        if gold:
            for d in ('gold_pdfs', 'heldout/gold'): os.makedirs(os.path.join(out, d), exist_ok=True)
            shutil.copyfile(dict((r, p) for r, p, _ in pdfs)[roll], os.path.join(out, 'gold_pdfs', os.path.basename(keys[roll])))
            with open(os.path.join(out, 'heldout', 'gold', iid + '.jsonl'), 'w', encoding='utf-8') as f:
                for x in gold: f.write(json.dumps(x, ensure_ascii=False) + '\n')
    st['cpu_s'] = round(cpu, 1); st['wall_s'] = round(time.time() - t0, 1); st['lines'] = len(rows)
    os.makedirs(os.path.dirname(done), exist_ok=True)
    with open(done + '.tmp', 'w', encoding='utf-8') as f:
        for x in rows: f.write(json.dumps(x, ensure_ascii=False) + '\n')
    with open(os.path.join(out, split_, 'parts', iid + '.stats.json'), 'w') as f: json.dump(st, f)
    os.replace(done + '.tmp', done)
    shutil.rmtree(wd, ignore_errors=True)
    return iid, dict(st)


# ---------------------------------------------------------------- plan, run, pack

def inventory(out):
    p = os.path.join(out, 'ocr_inventory.json')
    if not os.path.exists(p):
        c, inv = s3(), []
        for pg in c.get_paginator('list_objects_v2').paginate(Bucket=BUCKET, Prefix=OCR):
            inv += [(o['Key'], o['Size']) for o in pg.get('Contents', []) if o['Key'].endswith('.jsonl.gz')]
        json.dump(inv, open(p, 'w'))
    return json.load(open(p))


def plan(out):
    """Items in rounds: round k takes the k-th part (seeded shuffle) of every AC and roll group, so an early stop still covers all ACs."""
    parts = collections.defaultdict(list)
    for k, _ in inventory(out):
        x = k[len(OCR):].split('/')
        g = '2025' if x[0] == 'S25-2025-SSR' else '2026'
        ac, part = int(x[-2]), int(x[-1].split('.')[0])
        parts[(g, ac)].append(part)
    rnd = random.Random(1201)
    for k in sorted(parts): parts[k].sort(); rnd.shuffle(parts[k])
    keys = sorted(parts); rnd.shuffle(keys)
    n = max(len(v) for v in parts.values())
    return [(g, ac, parts[(g, ac)][i]) for i in range(n) for g, ac in keys if i < len(parts[(g, ac)])]


def counts(out):
    n = collections.Counter()
    for s in ('train', 'heldout'):
        d = os.path.join(out, s, 'parts')
        for f in (os.listdir(d) if os.path.isdir(d) else []):
            if f.endswith('.stats.json'): n[s] += json.load(open(os.path.join(d, f))).get('lines', 0)
    return n


def free_gb(path):
    s = os.statvfs(path); return s.f_bavail * s.f_frsize / 2**30


def run(a):
    out = os.path.abspath(os.path.expanduser(a.out)); os.makedirs(out, exist_ok=True); os.chdir(out)
    items = plan(out)
    n = counts(out)
    want = {'train': a.train, 'heldout': a.heldout}
    print(f'{len(items)} items planned; lines so far {dict(n)}', flush=True)
    todo, fails = iter(items), 0
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        fut = set()
        while True:
            while len(fut) < a.jobs:
                it = next(todo, None)
                if it is None: break
                s = 'heldout' if heldout(it[1]) else 'train'
                if n[s] >= want[s]: continue
                if os.path.exists(os.path.join(out, s, 'parts', item_id(*it) + '.jsonl')): continue
                fut.add(ex.submit(process_item, out, *it, a.ocr_workers))
            if not fut: break
            dn, fut = cf.wait(fut, return_when=cf.FIRST_COMPLETED)
            for f in dn:
                try:
                    iid, st = f.result()
                except Exception as e:   # noqa: BLE001  one bad item must not stop the run (retried on the next start)
                    print('FAILED', type(e).__name__, str(e)[:300], flush=True)
                    fails += 1
                    if fails >= 5: print('5 failures in a row: stopping', flush=True); todo = iter(())
                    continue
                fails = 0
                if st:
                    n['heldout' if heldout(int(iid.split('_')[1])) else 'train'] += st['lines']
                    print(time.strftime('%H:%M:%S'), iid, 'lines', st['lines'], 'cpu', st['cpu_s'], 'wall', st['wall_s'], 'total', dict(n),
                          f'free {free_gb(out):.0f}G', flush=True)
            if a.stop_file and os.path.exists(a.stop_file): print('stop file seen', flush=True); todo = iter(())
    print('done', dict(n), flush=True)


def pack(a):
    out = os.path.abspath(os.path.expanduser(a.out))
    stats = {}
    for s in ('train', 'heldout'):
        d = os.path.join(out, s)
        st, L = collections.Counter(), 0
        with open(os.path.join(d, 'labels.jsonl'), 'w', encoding='utf-8') as fo:
            for f in sorted(os.listdir(os.path.join(d, 'parts'))):
                p = os.path.join(d, 'parts', f)
                if f.endswith('.stats.json'): st.update(json.load(open(p))); st['items'] += 1
                elif f.endswith('.jsonl'):
                    for l in open(p, encoding='utf-8'):
                        r = json.loads(l); r.pop('reads', None) if a.slim else None
                        fo.write(json.dumps(r, ensure_ascii=False) + '\n'); L += 1
        st['labels'] = L
        stats[s] = dict(sorted(st.items()))
        tar = os.path.join(out, f'ben_{s}.tar')
        with tarfile.open(tar + '.tmp', 'w') as t:
            t.add(os.path.join(d, 'labels.jsonl'), 'labels.jsonl')
            t.add(os.path.join(d, 'lines'), 'lines')
        os.replace(tar + '.tmp', tar)
    json.dump(stats, open(os.path.join(out, 'stats.json'), 'w'), indent=1)
    gd = os.path.join(out, 'heldout', 'gold')
    G = [json.loads(l) for f in sorted(os.listdir(gd)) for l in open(os.path.join(gd, f), encoding='utf-8')] if os.path.isdir(gd) else []
    G = random.Random(400).sample(G, min(400, len(G)))
    with open(os.path.join(out, 'heldout_boxes.jsonl'), 'w', encoding='utf-8') as f:
        for x in sorted(G, key=lambda x: (x['ac'], x['part'], x['roll'], x['page'], x['box'])): f.write(json.dumps(x, ensure_ascii=False) + '\n')
    used = {x['pdf'] for x in G}
    pd = os.path.join(out, 'gold_pdfs')
    for f in (os.listdir(pd) if os.path.isdir(pd) else []):
        if f not in used: os.remove(os.path.join(pd, f))
    print(json.dumps({s: {k: v for k, v in st.items() if not k.startswith('off_char_')} for s, st in stats.items()}, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'pack'])
    ap.add_argument('--out', default='~/data/ben-lines')
    ap.add_argument('--jobs', type=int, default=2)
    ap.add_argument('--ocr-workers', type=int, default=3)
    ap.add_argument('--train', type=int, default=400000)
    ap.add_argument('--heldout', type=int, default=20000)
    ap.add_argument('--stop-file', default='')
    ap.add_argument('--slim', action='store_true', help='pack without the per-engine reads')
    a = ap.parse_args()
    run(a) if a.cmd == 'run' else pack(a)
