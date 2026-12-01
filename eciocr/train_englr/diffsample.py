"""diffsample.py DIFFS.json N SEED PREFIX [--all-unflagged-of OUTDIR]: random sample of unflagged 'other' diff fields -> PREFIX{i}.jsonl (8 per sheet)."""
import json, random, sys
R = [r for r in json.load(open(sys.argv[1])) if not r['fl'] and r['cl'] == 'other']
n, seed, pre = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
random.seed(seed); S = random.sample(R, min(n, len(R)))
for i in range(0, len(S), 8):
    with open(f'{pre}{i // 8}.jsonl', 'w') as f:
        for r in S[i:i + 8]:
            f.write(json.dumps(dict(r, label=f"{r['state']} {r['field']}: low={r['low']!r} twin={r['twin']!r}")) + '\n')
json.dump(S, open(pre + 'sample.json', 'w'))
print(len(R), 'unflagged other diffs; sample', len(S))
