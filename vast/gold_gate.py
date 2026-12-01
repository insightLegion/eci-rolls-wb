"""Gate for a new box (2026-11-28): its gold output (gold_run.py on the 54 gold PDFs) against the reference TensorRT output
(vast/ref/out_trt, RTX 4090; scored in models2/gpu/RESULT.md). Exit 0 only when no value of a field that is unflagged in
either run differs and the record sets are the same; flag-set and flagged-value differences are counted and printed.
  python gold_gate.py NEW_OUT_DIR [REF_DIR]
"""
import glob, json, os, sys
F = ['code', 'serial_no', 'epic', 'name', 'relation_label', 'relation_name', 'house_no', 'age', 'gender', 'part_no', 'section']
new = sys.argv[1]; ref = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ref', 'out_trt')
c = {'records': 0, 'box_set_diff': 0, 'unflagged_value_diff': 0, 'flagged_value_diff': 0, 'flag_set_diff': 0, 'missing_files': 0}
ex = []
for f in sorted(glob.glob(ref + '/*/*.jsonl')):
    g = os.path.join(new, os.path.relpath(f, ref))
    if not os.path.exists(g):
        c['missing_files'] += 1; continue
    a = {(r['page'], r['box']): r for r in map(json.loads, open(f))}
    b = {(r['page'], r['box']): r for r in map(json.loads, open(g))}
    c['records'] += len(b)
    if set(a) != set(b): c['box_set_diff'] += 1
    for k in set(a) & set(b):
        fa, fb = set(a[k].get('flags') or []), set(b[k].get('flags') or [])
        if fa != fb: c['flag_set_diff'] += 1
        for x in F:
            if (a[k].get(x) or '') != (b[k].get(x) or ''):
                if x in fa or x in fb: c['flagged_value_diff'] += 1
                else: c['unflagged_value_diff'] += 1; ex.append((os.path.basename(f)[:40], k, x, a[k].get(x), b[k].get(x)))
print(json.dumps(c))
for e in ex[:10]: print('  unflagged diff:', e)
sys.exit(0 if c['records'] and not (c['unflagged_value_diff'] or c['box_set_diff'] or c['missing_files']) else 1)
