"""eval_lines.py: line accuracy of CRNN model dirs on a labels folder, through the engine's own batch code (Engines._crnn_batch).

  python train_ben/eval_lines.py DATA_DIR MODEL_DIR [MODEL_DIR ...] [--max N] [--threads 4] [--out result.json]

DATA_DIR: labels.jsonl (+ lines/). Rows with "hard" (hard_split.py) are also scored on their own.
Exact = the read equals the label after crnn.norm_text. Also: character error rate (edit distance / label length).
"""
import argparse, collections, json, os, sys
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'eciocr', 'prod'))
import crnn as C   # noqa: E402
from rapidfuzz.distance import Levenshtein   # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('data'); ap.add_argument('models', nargs='+')
    ap.add_argument('--max', type=int, default=0); ap.add_argument('--threads', type=int, default=4); ap.add_argument('--out', default='')
    a = ap.parse_args()
    import onnxruntime as ort
    from eci_ocr import Engines
    rows = [json.loads(l) for l in open(os.path.join(a.data, 'labels.jsonl'), encoding='utf-8') if l.strip()]
    if a.max: rows = rows[:a.max]
    base = a.data if os.path.exists(os.path.join(a.data, rows[0]['img'])) else os.path.join(a.data, 'lines')
    ims = [cv2.imread(os.path.join(base, r['img']), cv2.IMREAD_GRAYSCALE) for r in rows]
    gold = [C.norm_text(r['text']) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: ims[i].shape[1] * 48 / ims[i].shape[0])   # width-sorted batches, like the engine
    res = {}

    def ocria_batch(s, CH, bims):
        """OCRia-nano-1 rec_world (llamaindex, evaluation licence): height 32, no pad, no invert, /255, right pad white, ids out."""
        import numpy as np
        xs = [cv2.resize(im, (min(960, max(16, round(im.shape[1] * 32 / im.shape[0] / 4) * 4)), 32), interpolation=cv2.INTER_CUBIC)
              for im in bims]
        X = np.ones((len(xs), 1, 32, max(x.shape[1] for x in xs)), np.float32)
        for i, x in enumerate(xs): X[i, 0, :, :x.shape[1]] = x / 255.0
        ids = s.run(None, {'x': X})[0]
        out = []
        for row, x in zip(ids, xs):
            t, prev = [], 0
            for k in row[: x.shape[1] // 4 + 2]:
                if k != prev and k != 0: t.append(CH[k - 1])
                prev = k
            out.append(''.join(t))
        return out

    for md in a.models:
        if os.path.exists(os.path.join(md, 'rec_world.onnx')):
            so = ort.SessionOptions(); so.intra_op_num_threads = a.threads
            s = ort.InferenceSession(os.path.join(md, 'rec_world.onnx'), so, providers=['CPUExecutionProvider'])
            CH = json.load(open(os.path.join(md, 'rec_world.charset.json'), encoding='utf-8'))
            batch = lambda bims, s=s, CH=CH: ocria_batch(s, CH, bims)
        else:
            batch = None
        if batch is None:
            so = ort.SessionOptions(); so.intra_op_num_threads = a.threads
            s = ort.InferenceSession(os.path.join(md, 'crnn.onnx'), so, providers=['CPUExecutionProvider'])
            CH = json.load(open(os.path.join(md, 'charset.json'), encoding='utf-8'))
            batch = lambda bims, s=s, CH=CH: Engines._crnn_batch(s, s.get_inputs()[0].name, CH, bims)
        reads = [None] * len(rows)
        for j in range(0, len(order), 64):
            b = order[j:j + 64]
            for i, o in zip(b, batch([ims[i] for i in b])):
                reads[i] = C.norm_text(o[0] if isinstance(o, tuple) else o)
        cnt = collections.Counter(); ed = collections.Counter(); ln = collections.Counter()
        for r, g, p in zip(rows, gold, reads):
            for k in ('all', 'field:' + r.get('field', '?'), 'hard' if r.get('hard') else 'easy'):
                cnt[k + ':n'] += 1; cnt[k + ':ok'] += p == g; ed[k] += Levenshtein.distance(p, g); ln[k] += len(g)
        out = {k: dict(n=cnt[k + ':n'], acc=round(100 * cnt[k + ':ok'] / cnt[k + ':n'], 2), cer=round(100 * ed[k] / max(1, ln[k]), 3))
               for k in sorted(ed)}
        res[os.path.basename(os.path.normpath(md))] = out
        print(os.path.basename(os.path.normpath(md)), json.dumps(out, ensure_ascii=False), flush=True)
    if a.out: json.dump(res, open(a.out, 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
