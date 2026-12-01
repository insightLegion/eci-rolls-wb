"""twinsheet.py SCORE.json TRUTH.jsonl FIELDS OUTPREFIX [N] : silent cases of a scored dir: low-res crop + the high-res S13 GE twin crop
(found by EPIC in /root/out/k11/twin) -> OUTPREFIX{i}.jsonl case files for boxsheet.py (pairs of rows)."""
import json, glob, sys
sc = json.load(open(sys.argv[1]))['silent']; T = {json.loads(l)['key']: json.loads(l) for l in open(sys.argv[2])}
fields = sys.argv[3].split(','); pre = sys.argv[4]; N = int(sys.argv[5]) if len(sys.argv) > 5 else 16
tw = {}
for f in glob.glob('/root/out/k11/twin/*.jsonl'):
    for l in open(f):
        r = json.loads(l); tw[r['epic']] = r
rows = []
for k, w in sc:
    if not any(f in w for f in fields): continue
    t = T[k]; h = tw.get(t['epic'])
    rows.append(dict(src=t['src'], page=t['page'], bbox=t['bbox'], label=f'LOW {w}'))
    if h: rows.append(dict(src=h['source'], page=h['page'], bbox=h['bbox'], label=f"HI twin {h.get('house_no')!r} {h.get('name')!r}"))
    if len(rows) >= 2 * N: break
for i in range(0, len(rows), 8):
    open(f'{pre}{i // 8}.jsonl', 'w').write(''.join(json.dumps(r) + '\n' for r in rows[i:i + 8]))
print(len(rows))
