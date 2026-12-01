"""pick.py: choose the held-out TEST parts and the TRAINING parts (seed 20261130). English gold ACs are never used.
TEST: S13 5 ACs x 2 parts (2024 DR + 2024 FIR low-res, 2024 GE high-res twin of the same part);
      S01 3 ACs x 2 parts (2025 DR + FIR low-res) + 1 part 2024 GE (low-res); truth twin = SIR 2026 OCR (bucket) of the same part;
      S02 3 ACs x 1 part (2025 DR + FIR) + 1 part 2024 GE; truth twin = SIR 2026 OCR of the same part.
TRAIN: S13 150 ACs x 1 part (DR low + GE high); S01 40 ACs x 1 part DR 2025; S02 25 ACs x 1 part DR 2025 (+ SIR OCR).
Writes picks.json and key lists keys_test_form.txt, keys_test_ocr.txt, keys_train_form.txt, keys_train_ocr.txt."""
import collections, json, random
R = random.Random(20261130)
G = json.load(open('/home/sarthak/projects/eci-data/models2/eng_gold_acs.json'))['acs']
gold = {(s, a) for s, v in G.items() for a in v}
P = {}
for roll in ['S13-2024-DR', 'S13-2024-GEN-FIR', 'S13-2024-FIR', 'S01-2025-DR', 'S01-2025-FIR', 'S01-2024-GEN-FIR', 'S02-2025-DR',
             'S02-2025-FIR', 'S02-2024-GEN-FIR']:
    d = collections.defaultdict(dict)
    for l in open(f'parts_{roll}.txt'):
        rid, key, n = l.split()
        _, ac, part = rid.split('/')
        d[int(ac)][int(part)] = (key, int(n))
    P[roll] = d
picks = dict(test=[], train=[])


def both(rolls, ac):
    s = None
    for r in rolls:
        ps = set(P[r].get(ac, {}))
        s = ps if s is None else s & ps
    return sorted(s or [])


used = set()
def choose(state, rolls, n_ac, n_part, tag, extra=None):
    acs = sorted(a for a in P[rolls[0]] if (state, a) not in gold and (state, a) not in used and len(both(rolls, a)) >= n_part)
    out = []
    for a in R.sample(acs, n_ac):
        used.add((state, a))
        for p in R.sample(both(rolls, a), n_part):
            out.append(dict(state=state, ac=a, part=p, rolls=rolls, keys={r: P[r][a][p] for r in rolls}))
        if extra:   # one more part of another roll of the same AC (GE 2024)
            ps = sorted(P[extra].get(a, {}))
            if ps:
                p = R.choice(ps); out.append(dict(state=state, ac=a, part=p, rolls=[extra], keys={extra: P[extra][a][p]}))
    picks[tag] += out


choose('S13', ['S13-2024-DR', 'S13-2024-FIR', 'S13-2024-GEN-FIR'], 5, 2, 'test')
choose('S01', ['S01-2025-DR', 'S01-2025-FIR'], 3, 2, 'test', extra='S01-2024-GEN-FIR')
choose('S02', ['S02-2025-DR', 'S02-2025-FIR'], 3, 1, 'test', extra='S02-2024-GEN-FIR')
choose('S13', ['S13-2024-DR', 'S13-2024-GEN-FIR'], 150, 1, 'train')
choose('S01', ['S01-2025-DR'], 40, 1, 'train')
choose('S02', ['S02-2025-DR'], 25, 1, 'train')
json.dump(picks, open('picks.json', 'w'), indent=0)
for tag in ('test', 'train'):
    form = sorted({v for p in picks[tag] for v in p['keys'].values()})
    open(f'keys_{tag}_form.txt', 'w').write(''.join(f'{k} {n}\n' for k, n in form))
    ocr = sorted({(p['state'], p['ac'], p['part']) for p in picks[tag] if p['state'] in ('S01', 'S02')})
    open(f'keys_{tag}_ocr.txt', 'w').write(''.join(f'eci-rolls-all-ocr/ocr/{s}/ENG/{a}/{q}.jsonl.gz\n' for s, a, q in ocr))
    print(tag, 'items', len(picks[tag]), 'form PDFs', len(form), 'MB', round(sum(n for _, n in form) / 1e6), 'SIR ocr files', len(ocr))
print('test ACs', sorted({(p['state'], p['ac']) for p in picks['test']}))
