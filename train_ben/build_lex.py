"""build_lex.py: Bengali name-token counts for the mark-variant guard (parse_ben.lex_suspect), from much more data than ben_lex.json.

  python -I train_ben/build_lex.py --out ~/data/ben-lex [--roll S25-2026-FIR] [--s03]

Sources (bucket eci-rolls, read key in the environment):
  S25 Parquet (eci-rolls-all-parquet/parquet/S25/<roll>/BEN/ac_<n>/data.parquet): tokens of name and relation_name where that
      field is not flagged. Held-out ACs (ac % 10 == 7) are left out, so the gold boxes do not see their own names.
  --s03: the 2027 text layer of Assam's Bengali ACs 114-126 (eci-rolls-ssr-text/hints/S03-2027-DR/<ac>.jsonl.gz): printed text,
      not OCR. Counted in a second table (s03) and added to the total.
Output: OUT/lex_<roll>.json {token: count} (+ lex_s03.json), OUT/ben_lex_big.json (the sum), OUT/build.log.
"""
import argparse, collections, gzip, json, os, re, sys, time

TOK = re.compile(r'[ঀ-৿]+')


def s3():
    import boto3
    return boto3.client('s3', endpoint_url=os.environ['AWS_ENDPOINT_URL'])


def count_parquet(path, cnt):
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=['name', 'relation_name', 'flags', 'not_voter_box']).to_pydict()
    n = 0
    for nm, rn, fl, nv in zip(t['name'], t['relation_name'], t['flags'], t['not_voter_box']):
        if nv: continue
        fl = set(fl or [])
        for f, v in (('name', nm), ('relation_name', rn)):
            if v and f not in fl:
                cnt.update(TOK.findall(v)); n += 1
    return n


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default='~/data/ben-lex'); ap.add_argument('--roll', default='S25-2026-FIR')
    ap.add_argument('--s03', action='store_true'); a = ap.parse_args()
    out = os.path.expanduser(a.out); os.makedirs(out, exist_ok=True)
    c = s3(); log = open(os.path.join(out, 'build.log'), 'a')
    cnt = collections.Counter(); fields = 0
    for ac in range(1, 295):
        if ac % 10 == 7: continue
        key = f'eci-rolls-all-parquet/parquet/S25/{a.roll}/BEN/ac_{ac}/data.parquet'
        tmp = os.path.join(out, f'tmp_{ac}.parquet')
        try:
            c.download_file('eci-rolls', key, tmp)
        except Exception as e:   # noqa: BLE001  (a missing AC is logged, not fatal)
            print(ac, 'missing', str(e)[:80], file=log, flush=True); continue
        fields += count_parquet(tmp, cnt); os.remove(tmp)
        print(time.strftime('%H:%M:%S'), ac, fields, len(cnt), file=log, flush=True)
    json.dump(dict(cnt.most_common()), open(os.path.join(out, f'lex_{a.roll}.json'), 'w'), ensure_ascii=False)
    total = collections.Counter(cnt)
    if a.s03:
        s = collections.Counter()
        for ac in range(114, 127):
            tmp = os.path.join(out, f'hint_{ac}.jsonl.gz')
            c.download_file('eci-rolls', f'eci-rolls-ssr-text/hints/S03-2027-DR/{ac}.jsonl.gz', tmp)
            for l in gzip.open(tmp, 'rt', encoding='utf-8'):
                r = json.loads(l)
                for f in ('name', 'relation_name'): s.update(TOK.findall(r.get(f) or ''))
            os.remove(tmp)
        json.dump(dict(s.most_common()), open(os.path.join(out, 'lex_s03.json'), 'w'), ensure_ascii=False)
        total.update(s)
    json.dump(dict(total.most_common()), open(os.path.join(out, 'ben_lex_big.json'), 'w'), ensure_ascii=False)
    print('done', fields, 'fields', len(total), 'tokens', file=log, flush=True)


if __name__ == '__main__':
    sys.exit(main())
