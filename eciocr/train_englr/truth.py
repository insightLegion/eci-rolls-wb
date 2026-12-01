"""truth.py LOWDIR TWINDIR SIRDIR OUT.jsonl : truth for the low-resolution test records from a high-resolution twin, by EPIC.
Twin of a low-res record (same state, AC, part; EPIC unique on both sides; twin record UNFLAGGED):
  S13: the 2024 GE roll of the same part (TWINDIR/<GE pdf>.jsonl, read here with engK11 at 240 dpi);
  S01 / S02: the SIR 2026 draft roll of the same AC (all parts: SIRDIR/*ocr__<state>__ENG__<ac>__*.jsonl.gz, production engK11 output).
Per field (name, relation_name, relation_label, gender; S13 also house_no, age) the truth is:
  'same'  low == twin (exact);
  'conf'  low != twin but equal after the confusable fold (i l I 1 | ! -> l, rn -> m, cl -> d, vv -> w, case kept) : twin value
          (the print is the same text; the low-res read is the error);
  'diff'  any other difference: no automatic truth (real change between rolls OR an OCR error); listed for the eye check.
Only the low-res DraftRoll / GE PDFs are scored here (codes: see codes.py). Output: one line per low-res voter record
{key, src, page, box, bbox, flags, epic, twin: {field: value}, cls: {field: same|conf|diff}}."""
import collections, glob, gzip, json, os, re, sys
LOW, TWIN, SIR, OUT = sys.argv[1:5]
TEST = {(p['state'], p['ac'], p['part']) for p in json.load(open('/root/kit/picks.json'))['test']}
FOLD = [('rn', 'm'), ('cl', 'd'), ('vv', 'w'), ('I', 'l'), ('i', 'l'), ('1', 'l'), ('|', 'l'), ('!', 'l'), ('í', 'l')]


def fold(s):
    s = re.sub(r'\s+', ' ', s or '').strip()
    for a, b in FOLD: s = s.replace(a, b)
    return s


def load(f):
    op = gzip.open if f.endswith('.gz') else open
    return [json.loads(l) for l in op(f, 'rt') if l.strip()]


def by_epic(recs):
    d = collections.defaultdict(list)
    for r in recs:
        if not r.get('not_voter_box') and r.get('epic'): d[r['epic']].append(r)
    return d


rel = lambda v: re.sub(r"'?s?\s*name$", '', (v or '').lower()).strip()   # noqa: E731
out = open(OUT, 'w'); st = collections.Counter()
for f in sorted(glob.glob(f'{LOW}/*.jsonl')):
    b = os.path.basename(f)
    if 'FinalRoll' in b and '-FC-' not in b: continue          # SSR final rolls: codes only
    m = re.search(r'-(S\d\d)-(\d+)-.*-ENG-(\d+)-', b); state, ac, part = m.group(1), int(m.group(2)), int(m.group(3))
    if (state, ac, part) not in TEST: continue
    if state == 'S13':
        tw = glob.glob(f'{TWIN}/2024-FC-EROLLGEN-S13-{ac}-FinalRoll-Revision2-ENG-{part}-WI.jsonl')
        if '-FC-' in b or not tw: continue
        T = by_epic(load(tw[0])); fields = ['name', 'relation_name', 'relation_label', 'gender', 'house_no', 'age']
    else:
        tw = glob.glob(f'{SIR}/*ocr__{state}__ENG__{ac}__*.jsonl.gz')   # the whole AC: SIR 2026 renumbered the parts
        if not tw: st['no_twin_file'] += 1; continue
        T = by_epic([x for t in tw for x in load(t) if x.get('roll', '-DR').endswith('-DR')]);   # S02 outputs hold DR + FIR records
        fields = ['name', 'relation_name', 'relation_label', 'gender']
    L = by_epic(load(f))
    for e, rs in L.items():
        if len(rs) != 1: st['dup_epic'] += len(rs); continue
        r = rs[0]; st['low'] += 1
        t = T.get(e)
        if not t or len(t) != 1: st['no_match'] += 1; continue
        t = t[0]
        if t.get('flags'): st['twin_flagged'] += 1; continue
        cls, tv = {}, {}
        for k in fields:
            a, z = r.get(k) or '', t.get(k) or ''
            if k == 'relation_label' and state != 'S13': a, z = rel(a), rel(z)
            tv[k] = z
            cls[k] = 'same' if a == z else ('conf' if fold(a) == fold(z) else 'diff')
            st[f'{k}_{cls[k]}'] += 1
        st['matched'] += 1
        out.write(json.dumps(dict(key=f'{r["source"]}|{r["page"]}|{r["box"]}', src=r['source'], state=state, page=r['page'], box=r['box'], bbox=r['bbox'],
                                  epic=e, twin=tv, cls=cls, low={k: r.get(k) for k in fields}, flags=r.get('flags', [])), ensure_ascii=False) + '\n')
print(dict(sorted(st.items())))
