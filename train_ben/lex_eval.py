"""lex_eval.py: what the mark-variant lexicon guard (parse_ben.lex_suspect) catches and what it costs.

  python train_ben/lex_eval.py GOLD.jsonl CAND.json HELDOUT.parquet [HELDOUT.parquet ...] --lex A.json --lex B.json

GOLD / CAND: gold_ben merge output and the lbR5 candidates (sheets/candidates.json). For name and relation_name:
  caught = wrong lbR5 values the guard flags; false = right values the guard flags.
HELDOUT parquet (held-out ACs, not in the lexicon): share of unflagged name fields the guard would flag (the extra flag rate).
Each lexicon runs with insertions only (production rule) and with ECI_BEN_LEX_DEL deletions too.
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'eciocr', 'ocr')); sys.path.insert(0, HERE)
import parse_ben as P   # noqa: E402
from gold_ben import norm   # noqa: E402

F = ('name', 'relation_name')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('gold'); ap.add_argument('cand'); ap.add_argument('parquet', nargs='*')
    ap.add_argument('--lex', action='append', required=True); ap.add_argument('--r', type=float, default=3); ap.add_argument('--m', type=int, default=3)
    a = ap.parse_args()
    P.LEX_R, P.LEX_M = a.r, a.m
    gold = [json.loads(l) for l in open(a.gold, encoding='utf-8') if l.strip()]
    cand = {(c['pdf'], c['page'], c['box']): c for c in json.load(open(a.cand, encoding='utf-8'))}
    pairs = []   # (lbR5 value, right?)
    for g in gold:
        c = cand[(g['pdf'], g['page'], g['box'])]
        for f in F:
            if f not in g.get('unsure', []): pairs.append((c.get(f) or '', norm(c.get(f)) == norm(g.get(f))))
    vals = []
    if a.parquet:
        import pyarrow.parquet as pq
        for p in a.parquet:
            t = pq.read_table(p, columns=list(F) + ['flags', 'not_voter_box']).to_pydict()
            for i in range(len(t['flags'])):
                if t['not_voter_box'][i]: continue
                vals += [t[f][i] for f in F if t[f][i] and f not in (t['flags'][i] or [])]
    print(f'gold fields {len(pairs)} (wrong {sum(not ok for _, ok in pairs)}), held-out unflagged name fields {len(vals)}')
    for lex in a.lex:
        for dele in (False, True):
            P._LEX = json.load(open(lex, encoding='utf-8'))
            caught = sum(P.lex_suspect(v, lex, dele) for v, ok in pairs if not ok)
            false = sum(P.lex_suspect(v, lex, dele) for v, ok in pairs if ok)
            extra = sum(P.lex_suspect(v, lex, dele) for v in vals)
            print(json.dumps(dict(lex=os.path.basename(lex), deletions=dele, r=a.r, m=a.m, caught=caught, false_on_gold=false,
                                  heldout_extra_flag_pct=round(100 * extra / max(1, len(vals)), 3))), flush=True)


if __name__ == '__main__':
    main()
