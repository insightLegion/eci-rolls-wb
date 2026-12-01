"""Compare two kl_gate.py outputs (e.g. CPU reference vs GPU box): records by (roll, page, box). Exit 0 when the record sets are
the same and no value of a field that is unflagged in either run differs (rule of gold_gate.py).  kl_gate_cmp.py REF_DIR NEW_DIR"""
import glob, json, os, sys
F = ['code', 'serial_no', 'epic', 'name', 'relation_label', 'relation_name', 'house_no', 'age', 'gender', 'part_no', 'section']
ref, new = sys.argv[1], sys.argv[2]
c = dict(records=0, box_set_diff=0, unflagged_value_diff=0, flagged_value_diff=0, flag_set_diff=0, missing_files=0)
ex = []
for f in sorted(glob.glob(ref + '/*.jsonl')):
    g = os.path.join(new, os.path.basename(f))
    if not os.path.exists(g):
        c['missing_files'] += 1; continue
    key = lambda r: (r.get('roll'), r['page'], r['box'])
    a = {key(r): r for r in map(json.loads, open(f))}
    b = {key(r): r for r in map(json.loads, open(g))}
    c['records'] += len(b)
    if set(a) != set(b): c['box_set_diff'] += 1
    for k in set(a) & set(b):
        fa, fb = set(a[k].get('flags') or []), set(b[k].get('flags') or [])
        c['flag_set_diff'] += fa != fb
        for fl in F:
            if a[k].get(fl) != b[k].get(fl):
                if fl in fa or fl in fb or a[k].get('not_voter_box') or b[k].get('not_voter_box'):
                    c['flagged_value_diff'] += 1
                else:
                    c['unflagged_value_diff'] += 1; ex.append((os.path.basename(f), k, fl, a[k].get(fl), b[k].get(fl)))
print(json.dumps(c))
for e in ex[:30]: print('UNFLAGGED DIFF', e)
sys.exit(0 if not c['box_set_diff'] and not c['unflagged_value_diff'] and not c['missing_files'] else 1)
