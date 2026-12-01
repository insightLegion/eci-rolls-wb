"""labels.py LOWDIR TWINDIR SIRDIR PICKS OUTDIR : training lines from REAL low-resolution crops (production cut, ECI_LINE_DUMP of
an engK11 run) labelled with the high-resolution twin's value of the same voter (EPIC unique on both sides, twin unflagged).
Only the TRAIN picks (pick.py); test ACs and English gold ACs never appear. Boxes with wrap lines (more than line0..line3) skipped.
Line text = the low-res CRNN majority read with the value part (after the colon) replaced by the twin value, when:
  value == twin (easy)  or  fold(value) == fold(twin) (confusable: i/l/I/1, rn/m, cl/d, vv/w)  or  Levenshtein <= 1 and some
  engine of the box read the twin value exactly (hard-other). Other differences = real change between rolls: line dropped.
  line0 name, line1 relation (label prefix must be a printed form; S13 also = twin label), line2 house + line3 age (S13 only:
  same-year twin), epic (easy only, 1 in 8). Easy lines kept 1 in 3 (name / relation) or 1 in 6 (house, age); hard all.
Output OUTDIR/lines/*.png + labels.jsonl {img, text, field, epic, state, ac, part, hard, kind} + stats.json."""
import collections, glob, gzip, json, os, random, re, shutil, sys
sys.path.insert(0, '/root/kit/repo/eciocr/ocr')
from parse_eng import COLON, LABELS   # noqa: E402
from rapidfuzz.distance import Levenshtein   # noqa: E402
LOW, TWIN, SIR, PICKS, OUT = sys.argv[1:6]
rnd = random.Random(1130)
FOLD = [('rn', 'm'), ('cl', 'd'), ('vv', 'w'), ('I', 'l'), ('i', 'l'), ('1', 'l'), ('|', 'l'), ('!', 'l')]
norm = lambda s: re.sub(r'\s+', ' ', s or '').strip()   # noqa: E731


def fold(s):
    s = norm(s)
    for a, b in FOLD: s = s.replace(a, b)
    return s


def load(f):
    op = gzip.open if f.endswith('.gz') else open
    return [json.loads(l) for l in op(f, 'rt') if l.strip()]


def by_epic(recs):
    d = collections.defaultdict(list)
    for r in recs:
        if not r.get('not_voter_box') and r.get('epic'): d[r['epic']].append(r)
    return {e: v[0] for e, v in d.items() if len(v) == 1}


train = {(p['state'], p['ac'], p['part']) for p in json.load(open(PICKS))['train']}
# v2 (--lexf LEX.json.gz): a 'conf' label (twin value differs from the low-res read only by i/l, rn/m, ...) is kept only when
# every changed token of the twin is at least as common in LEX as the low-res token (the 240 dpi twin also confuses I / i / l:
# test truth 'Mltesh', 'Mlsar'); house lines: a difference only in I / i case is dropped (print 'Ti 8365', twin read 'TI').
LEXF = sys.argv[sys.argv.index('--lexf') + 1] if '--lexf' in sys.argv else ''
LEX = json.load(gzip.open(LEXF, 'rt'))['counts'] if LEXF else {}
_tok = re.compile(r'[A-Za-z]+')


def lex_ok(val, z, key):
    if key == 'line2': return val.replace('I', 'i') != z.replace('I', 'i')
    a, b = _tok.findall(val), _tok.findall(z)
    if len(a) != len(b): return False
    return all(LEX.get(y.lower(), 0) >= LEX.get(x.lower(), 0) for x, y in zip(a, b) if x != y)
os.makedirs(f'{OUT}/lines', exist_ok=True)
lab = open(f'{OUT}/labels.jsonl', 'w'); st = collections.Counter()


def split(t):
    m = COLON.search(t)
    if not m or m.start() > 24: return None, None
    j = m.end()
    while j < len(t) and t[j] == ' ': j += 1
    return t[:j], t[j:]


def keep(hard, easy_rate):
    return hard or rnd.random() < easy_rate


for f in sorted(glob.glob(f'{LOW}/*.jsonl')):
    b = os.path.basename(f)[:-6]
    m = re.search(r'-(S\d\d)-(\d+)-.*-ENG-(\d+)-', b); state, ac, part = m.group(1), int(m.group(2)), int(m.group(3))
    if (state, ac, part) not in train or 'FinalRoll-Revision1' in b: continue
    if state == 'S13':
        tw = glob.glob(f'{TWIN}/2024-FC-EROLLGEN-S13-{ac}-FinalRoll-Revision2-ENG-{part}-WI.jsonl')
    else:
        tw = glob.glob(f'{SIR}/*ocr__{state}__ENG__{ac}__{part}.jsonl.gz')
    if not tw: st['no_twin'] += 1; continue
    T = by_epic(load(tw[0])); L = by_epic(load(f))
    ldir = f'{LOW}/lines/{b}'
    for e, r in L.items():
        st['low_boxes'] += 1
        t = T.get(e)
        if not t: st['box_no_match'] += 1; continue
        if t.get('flags'): st['box_twin_flagged'] += 1; continue
        lr = r.get('line_reads') or {}
        crnn = {n: v for n, v in lr.items() if n.startswith('crnn') and v}
        allr = {n: v for n, v in lr.items() if v}
        if not crnn: st['box_no_reads'] += 1; continue
        keys = set(k for v in crnn.values() for k in v)
        if any(k.startswith('line') and k not in ('line0', 'line1', 'line2', 'line3') for k in keys): st['box_wrap'] += 1; continue
        st['box_used'] += 1
        stem = r['line_stem']

        def emit(key, text, hard, kind, low=None):
            src = f'{ldir}/{stem}_{key}.png'
            if not os.path.exists(src): st['no_png'] += 1; return
            img = f'{stem}_{key}.png'
            shutil.copyfile(src, f'{OUT}/lines/{img}')
            lab.write(json.dumps(dict(img=img, text=text, field=key, epic=e, state=state, ac=ac, part=part, hard=hard, kind=kind, low=low)) + '\n')
            st[f'line_{key}_{kind}'] += 1

        for key, fld in (('line0', 'name'), ('line1', 'relation_name'), ('line2', 'house_no')):
            if key == 'line2' and state != 'S13': continue
            reads = [norm(v.get(key, '')) for v in crnn.values()]
            tmaj = collections.Counter(reads).most_common(1)[0][0]
            pre, val = split(tmaj)
            if pre is None: st[f'{key}_no_colon'] += 1; continue
            z = norm(t.get(fld))
            if not z: st[f'{key}_twin_empty'] += 1; continue
            if key == 'line1':
                pl = norm(pre.rstrip(' :;'))
                if pl not in LABELS: st['line1_bad_prefix'] += 1; continue
                if state == 'S13' and pl != norm(t.get('relation_label')): st['line1_label_differs'] += 1; continue
            text = pre + z
            hard = any(x != text for x in reads)
            if val == z: kind = 'easy' if not hard else 'hard_same'
            elif fold(val) == fold(z):
                kind = 'conf'; hard = True
                if LEXF and not lex_ok(val, z, key): st[f'{key}_conf_lex_dropped'] += 1; continue
            elif Levenshtein.distance(val, z) <= 1 and len(z) >= 4 and any(z in norm(v.get(key, '')) for v in allr.values()):
                kind = 'near'; hard = True
            else:
                st[f'{key}_changed'] += 1; continue
            if keep(hard, 1 / 3 if key != 'line2' else 1 / 6): emit(key, text, hard, kind, val)
            else: st[f'{key}_easy_skipped'] += 1
        if state == 'S13':   # age / gender line: kept only when the majority read parses to the twin's age and gender
            reads = [norm(v.get('line3', '')) for v in crnn.values()]
            tmaj = collections.Counter(reads).most_common(1)[0][0]
            mm = re.match(r'^Age\s*:\s*(\d+)\s+Gender\s*:\s*(\S.*)$', tmaj)
            if mm and mm.group(1) == t.get('age') and mm.group(2) == t.get('gender'):
                hard = any(x != tmaj for x in reads)
                if keep(hard, 1 / 6): emit('line3', tmaj, hard, 'easy' if not hard else 'hard_same')
        reads = [norm(v.get('epic', '')) for v in crnn.values()]
        if reads and all(x == e for x in reads) and rnd.random() < 1 / 8: emit('epic', e, False, 'easy')
lab.close()
json.dump(st, open(f'{OUT}/stats.json', 'w'), indent=1); print(dict(sorted(st.items())))
