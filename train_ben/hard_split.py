"""hard_split.py: make_lines output (OUT/<split>/parts/*.jsonl) -> training folders with labels.jsonl and a `lines` link.

  python train_ben/hard_split.py ~/data/ben-lines ~/data/ben-train [--val-easy 2700]

hard = at least one lbR5 CRNN read the crop differently from the label (after the trainer's text normalisation).
  DST/hard, DST/easy          train lines (the trainer takes all of hard and n of easy per epoch: --data easy:60000,hard)
  DST/val                     held-out: all hard lines + --val-easy easy lines (for best.pt)
  DST/heldout_all             every held-out line (for the final line score)
"""
import argparse, glob, json, os, random, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crnn as C   # noqa: E402


def is_hard(r):
    t = C.norm_text(r['text'])
    return any(C.norm_text(v) != t for e, v in (r.get('reads') or {}).items() if e.startswith('crnn'))


def rows(src, split):
    return [json.loads(l) for f in sorted(glob.glob(os.path.join(src, split, 'parts', '*.jsonl'))) for l in open(f, encoding='utf-8') if l.strip()]


def write(dst, name, rs, lines_dir):
    d = os.path.join(dst, name); os.makedirs(d, exist_ok=True)
    if not os.path.lexists(os.path.join(d, 'lines')): os.symlink(lines_dir, os.path.join(d, 'lines'))
    with open(os.path.join(d, 'labels.jsonl'), 'w', encoding='utf-8') as f:
        for r in rs: f.write(json.dumps(dict(r, img=os.path.basename(r['img']), hard=is_hard(r)), ensure_ascii=False) + '\n')
    print(name, len(rs))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('src'); ap.add_argument('dst'); ap.add_argument('--val-easy', type=int, default=2700)
    a = ap.parse_args(); src, dst = os.path.expanduser(a.src), os.path.expanduser(a.dst)
    tr, ho = rows(src, 'train'), rows(src, 'heldout')
    write(dst, 'hard', [r for r in tr if is_hard(r)], os.path.join(src, 'train', 'lines'))
    write(dst, 'easy', [r for r in tr if not is_hard(r)], os.path.join(src, 'train', 'lines'))
    easy = [r for r in ho if not is_hard(r)]; random.Random(0).shuffle(easy)
    write(dst, 'val', [r for r in ho if is_hard(r)] + easy[:a.val_easy], os.path.join(src, 'heldout', 'lines'))
    write(dst, 'heldout_all', ho, os.path.join(src, 'heldout', 'lines'))


if __name__ == '__main__':
    main()
