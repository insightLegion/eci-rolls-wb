"""score.py TRUTH.jsonl ADJ.jsonl OUTDIR [OUTDIR2 ...] [--list N] : low-res held-out scores of eci_ocr outputs.
Truth per record field (truth.py classes): 'same' and 'conf' -> the twin value; 'diff' -> the eye decision in ADJ.jsonl
({key, field, truth} ; truth null = real change between rolls / undecidable: field not scored); a 'diff' field without an eye
decision is not scored (counted as 'unresolved').
Per output dir: records scored, record accuracy (every scored field right), flag rate, unflagged accuracy, SILENT errors
(unflagged record with a wrong scored field) and their rate, name-field silent errors, confusable silent errors (wrong value
equal to the truth after the i/l, rn/m fold), per state."""
import collections, glob, json, os, re, sys
args = [a for a in sys.argv[1:] if not a.startswith('--')]
LIST = int(sys.argv[sys.argv.index('--list') + 1]) if '--list' in sys.argv else 0
TR, ADJ, OUTS = args[0], args[1], [a for a in args[2:] if not a.isdigit()]
FOLD = [('rn', 'm'), ('cl', 'd'), ('vv', 'w'), ('I', 'l'), ('i', 'l'), ('1', 'l'), ('|', 'l'), ('!', 'l')]


def fold(s):
    s = re.sub(r'\s+', ' ', s or '').strip()
    for a, b in FOLD: s = s.replace(a, b)
    return s


rel = lambda v: re.sub(r"'?s?\s*name$", '', (v or '').lower()).strip()   # noqa: E731
adj = {}
if os.path.exists(ADJ):
    for l in open(ADJ):
        if l.strip():
            a = json.loads(l); adj[(a['key'], a['field'])] = a['truth']
T = [json.loads(l) for l in open(TR)]
for o in OUTS:
    R = {}
    for f in glob.glob(f'{o}/*.jsonl'):
        for l in open(f):
            r = json.loads(l); R[f"{r['source']}|{r['page']}|{r['box']}"] = r
    st = collections.Counter(); bys = collections.defaultdict(collections.Counter); bad = []
    for t in T:
        r = R.get(t['key'])
        if r is None or r.get('not_voter_box'): st['missing'] += 1; continue
        truth = {}
        for k, c in t['cls'].items():
            if (t['key'], k) in adj:   # an eye decision overrides the twin value (also for 'same' / 'conf' fields)
                if adj[(t['key'], k)] is not None: truth[k] = adj[(t['key'], k)]
            elif c in ('same', 'conf'): truth[k] = t['twin'][k]
            elif False:
                if adj[(t['key'], k)] is not None: truth[k] = adj[(t['key'], k)]
            else: st['unresolved_fields'] += 1
        if not truth: continue
        fl = bool(r.get('flags'))
        wrong = []
        for k, v in truth.items():
            a = r.get(k) or ''
            if k == 'relation_label' and t['state'] != 'S13': a = rel(a)
            if a != v: wrong.append(k)
        s = bys[t['state']]
        for c in (st, s):
            c['n'] += 1; c['flag'] += fl; c['ok'] += not wrong
            if not fl:
                c['unfl'] += 1; c['unfl_ok'] += not wrong
                if wrong:
                    c['silent'] += 1
                    c['silent_name'] += any(k in ('name', 'relation_name') for k in wrong)
                    c['silent_conf'] += any(fold(r.get(k) or '') == fold(truth[k]) for k in wrong if k in ('name', 'relation_name'))
            if 'name' in truth: c['name_n'] += 1; c['name_ok'] += 'name' not in wrong
        if wrong and not fl: bad.append((t['key'], {k: (r.get(k), truth[k]) for k in wrong}))
    def line(c):
        n = max(1, c['n'])
        return (f"n {c['n']} rec {100 * c['ok'] / n:.2f} flag {100 * c['flag'] / n:.2f} unfl {100 * c['unfl_ok'] / max(1, c['unfl']):.2f} "
                f"silent {c['silent']} ({100 * c['silent'] / n:.2f} % of records) silent_name {c['silent_name']} silent_conf {c['silent_conf']} "
                f"name_acc {100 * c['name_ok'] / max(1, c['name_n']):.2f}")
    print(f'== {o}: missing {st["missing"]} unresolved fields {st["unresolved_fields"]}')
    print('  all ', line(st))
    for s in sorted(bys): print('  ', s, line(bys[s]))
    for b in bad[:LIST]: print('    ', b)
    json.dump(dict(all=st, by_state=bys, silent=bad), open(o.rstrip('/') + '.score.json', 'w'), ensure_ascii=False, indent=0)
