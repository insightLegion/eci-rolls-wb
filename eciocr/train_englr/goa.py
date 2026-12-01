"""goa.py DIR_A DIR_B : Goa (S05) / Assam (S03) low-res PDFs (englang test material) vs the 2027 SSR text layer of the same AC,
matched by EPIC. INDICATOR: the 2027 roll can differ for real (names corrected, 2-3 years later). Per dir: unflagged records
matched, name / relation_name agreement, flag rate. Then the PAIRED list: records unflagged in both dirs where A and B differ in
name or relation_name, with the 2027 value (the decisive cases; check by eye)."""
import collections, glob, gzip, json, os, re, sys
A, B = sys.argv[1:3]
H = {}
for f in glob.glob('/root/kit/englang/*hints*.jsonl.gz'):
    st, ac = re.search(r'__(S\d\d)-2027-DR__(\d+)\.jsonl', f).groups()
    for l in gzip.open(f, 'rt'):
        h = json.loads(l); H[(st, h.get('epic', '').strip().upper())] = h
n = lambda s: re.sub(r'\s+', ' ', str(s or '')).strip().casefold()   # noqa: E731


def load(d):
    R = {}
    for f in glob.glob(f'{d}/*.jsonl'):
        for l in open(f):
            r = json.loads(l)
            if not r.get('not_voter_box'): R[(r['source'], r['page'], r['box'])] = r
    return R


RA, RB = load(A), load(B)
for nm, R in ((A, RA), (B, RB)):
    st = collections.Counter()
    for k, r in R.items():
        s = re.search(r'-(S\d\d)-', k[0]).group(1); st['n'] += 1; st['flag'] += bool(r.get('flags'))
        h = H.get((s, (r.get('epic') or '').upper()))
        if r.get('flags') or not h: continue
        st['unfl_m'] += 1
        ok = all(n(r.get(f)) == n(h.get(f)) for f in ('name', 'relation_name'))
        st['unfl_ok'] += ok
    print(f"{nm}: records {st['n']} flag {100 * st['flag'] / st['n']:.2f} % ; unflagged matched {st['unfl_m']}, name+relation agree with 2027 "
          f"{st['unfl_ok']} ({100 * st['unfl_ok'] / max(1, st['unfl_m']):.2f} %)")
diffs = []
for k, a in RA.items():
    b = RB.get(k)
    if not b or a.get('flags') or b.get('flags'): continue
    s = re.search(r'-(S\d\d)-', k[0]).group(1); h = H.get((s, (a.get('epic') or '').upper())) or {}
    for f in ('name', 'relation_name'):
        if a.get(f) != b.get(f): diffs.append(dict(src=k[0], page=k[1], box=k[2], bbox=a['bbox'], field=f, a=a.get(f), b=b.get(f), h=h.get(f)))
c = collections.Counter('A=2027' if n(d['a']) == n(d['h']) else 'B=2027' if n(d['b']) == n(d['h']) else 'neither' for d in diffs)
print('paired unflagged differences', len(diffs), dict(c))
json.dump(diffs, open(B.rstrip('/') + '.goa_paired.json', 'w'), indent=0)
