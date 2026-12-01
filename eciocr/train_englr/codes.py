"""codes.py OUTDIR... : code-cell values of the English records (FinalRoll PDFs: SSR finals + GE 2024 finals), per dir:
value counts, how many are not a valid code (CODE_RE = '#' or S E R Q M + optional digit), the CRNN / Tesseract code reads of the
invalid ones (readings), and a case list (--cases FILE) for the eye check."""
import collections, glob, json, re, sys
CODE_RE = re.compile(r'(?:#|[SERQM])[0-9]?')
dirs = [a for a in sys.argv[1:] if not a.startswith('--')]
cases = sys.argv[sys.argv.index('--cases') + 1] if '--cases' in sys.argv else ''
if cases in dirs: dirs.remove(cases)
out = []
for d in dirs:
    c = collections.Counter(); inv = collections.Counter(); fl = collections.Counter()
    for f in glob.glob(f'{d}/*FinalRoll*.jsonl'):
        for l in open(f):
            r = json.loads(l)
            if r.get('not_voter_box'): continue
            v = r.get('code') or ''
            c[v] += 1
            if v and not CODE_RE.fullmatch(v):
                inv[v] += 1; fl['flagged' if 'code' in r.get('flags', []) else 'unflagged'] += 1
                out.append(dict(pdf=f, src=r['source'], page=r['page'], box=r['box'], bbox=r['bbox'], code=v, flags=r.get('flags'),
                                lr={k: x.get('code') for k, x in (r.get('line_reads') or {}).items()}))
    print(d, 'codes', dict(c.most_common(12)), 'invalid', dict(inv.most_common(8)), dict(fl))
if cases: open(cases, 'w').write(''.join(json.dumps(x) + '\n' for x in out))
