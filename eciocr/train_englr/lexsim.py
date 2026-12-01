"""lexsim.py TRUTH OUTDIR LEXOUT: offline study of an i/l + rn/m name guard on the low-res test outputs.
Lexicon = eciocr eng_name_lex counts + token counts of the TRAIN twins (high-res S13 GE outputs and SIR per-part outputs of the
train picks; test ACs never). Writes LEXOUT (json {counts}) and prints, per parameter set, new flags on silent-error records vs
on right unflagged records."""
import collections, glob, gzip, json, re, sys
TR, O, LEXOUT = sys.argv[1:4]
base = json.load(gzip.open('/root/kit/repo/eciocr/ocr/eng_name_lex.json.gz', 'rt'))['counts']
picks = json.load(open('/root/kit/picks.json'))['train']
tok = re.compile(r'[A-Za-z]+')
add = collections.Counter()
for p in picks:
    if p['state'] == 'S13':
        fs = glob.glob(f"/root/out/k11/twin/2024-FC-EROLLGEN-S13-{p['ac']}-FinalRoll-Revision2-ENG-{p['part']}-WI.jsonl")
    else:
        fs = glob.glob(f"/root/sir/*ocr__{p['state']}__ENG__{p['ac']}__{p['part']}.jsonl.gz")
    for f in fs:
        op = gzip.open if f.endswith('.gz') else open
        for l in op(f, 'rt'):
            r = json.loads(l)
            if r.get('not_voter_box') or r.get('flags'): continue
            for k in ('name', 'relation_name'):
                for t in tok.findall(r.get(k) or ''): add[t.lower()] += 1
C = collections.Counter(base); C.update(add)
json.dump(dict(note='eng_name_lex counts + high-res twin tokens of the eng-lowres TRAIN parts (S13 GE 2024, S01/S02 SIR 2026)', counts=dict(C)), gzip.open(LEXOUT, 'wt'))
print('lexicon tokens', len(base), '->', len(C), 'added token count', sum(add.values()))
T = {}
for l in open(TR):
    t = json.loads(l); T[t['key']] = t
R = {}
for f in glob.glob(f'{O}/*.jsonl'):
    for l in open(f):
        r = json.loads(l); R[f"{r['source']}|{r['page']}|{r['box']}"] = r
PAIRS = [('v', 'y'), ('rn', 'm'), ('cl', 'd'), ('j', 'i'), ('i', 'l'), ('l', 't')]
def neigh(t, pairs):
    sub = {}
    for a, b in pairs: sub.setdefault(a, []).append(b); sub.setdefault(b, []).append(a)
    for a, bs in sub.items():
        i = t.find(a)
        while i >= 0:
            for b in bs: yield t[:i] + b + t[i + len(a):]
            i = t.find(a, i + 1)
for pairs, cmax, nmin, ratio, pmin in [(PAIRS[:4], 2, 30, 30, 2), (PAIRS[:5], 2, 30, 30, 2), (PAIRS[:5], 5, 20, 10, 99), (PAIRS[:5], 10, 10, 5, 99), (PAIRS, 10, 10, 5, 99), (PAIRS[:5], 20, 10, 3, 99)]:
    st = collections.Counter()
    for key, t in T.items():
        r = R.get(key)
        if not r or r.get('flags'): continue
        truth = {k: t['twin'][k] for k in ('name', 'relation_name') if t['cls'].get(k) in ('same', 'conf')}
        wrong = any(r.get(k) != v for k, v in truth.items())
        hit = False
        for f in ('name', 'relation_name'):
            for tk in tok.findall(r.get(f) or ''):
                tk = tk.lower()
                if len(tk) < 3 or C.get(tk, 0) > cmax: continue
                best = max((C.get(x, 0) for x in neigh(tk, pairs)), default=0)
                if best >= nmin and best >= ratio * (C.get(tk, 0) + 1): hit = True
        st['wrong'] += wrong; st['flag_wrong'] += hit and wrong; st['flag_right'] += hit and not wrong; st['unfl'] += 1
    print(len(pairs), cmax, nmin, ratio, pmin, dict(st))
