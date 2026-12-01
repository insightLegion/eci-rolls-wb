"""hidiff.py DIR_A DIR_B [CASES.jsonl]: high-res S13 GE 2024 test PDFs: records unflagged in both A and B whose fields differ
(no truth here: the eye check decides), plus flag rates of A and B on the same files."""
import glob, json, os, sys
A, B = sys.argv[1:3]
F = ['name', 'relation_label', 'relation_name', 'house_no', 'age', 'gender', 'epic', 'serial_no', 'code']
def load(d, names=None):
    R = {}
    for f in glob.glob(d + '/*.jsonl'):
        if names is not None and os.path.basename(f) not in names: continue
        for l in open(f):
            r = json.loads(l)
            if not r.get('not_voter_box'): R[(r['source'], r['page'], r['box'])] = r
    return R
RB = load(B); names = {os.path.basename(f) for f in glob.glob(B + '/*.jsonl')}; RA = load(A, names)
out = []
for k, b in RB.items():
    a = RA.get(k)
    if not a or a.get('flags') or b.get('flags'): continue
    d = {f: (a.get(f), b.get(f)) for f in F if a.get(f) != b.get(f)}
    if d: out.append(dict(src=k[0], page=k[1], bbox=b['bbox'], label=f'A/B {d}'))
fa = sum(bool(r.get('flags')) for r in RA.values()); fb = sum(bool(r.get('flags')) for r in RB.values())
print(f'records A {len(RA)} B {len(RB)}; flagged A {fa} ({100*fa/max(1,len(RA)):.2f} %) B {fb} ({100*fb/max(1,len(RB)):.2f} %); unflagged-in-both differences {len(out)}')
if len(sys.argv) > 3: open(sys.argv[3], 'w').write(''.join(json.dumps(x) + '\n' for x in out))
for x in out[:30]: print(' ', x['label'])
