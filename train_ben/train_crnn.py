"""Train a Bengali CRNN-CTC line reader (plain PyTorch; CUDA with mixed precision, or CPU for a smoke test).

  python train_ben/train_crnn.py --data DIR[:n],DIR[:n] --val DIR --size base --epochs 10 --bs 128 --lr 1e-3 --out OUT [--init X] [--amp]
DIR = labels.jsonl ({img, text, field, epic, ...}) + images (DIR/img or DIR/lines/img); ':n' = n random lines of it per epoch
(0 or none = all). Text is NFC-normalised; lines with characters outside the lbR5 charset are dropped (counted in the log).
--init: a best.pt / last.pt, or an lbR5-style ONNX dir / file (converted by onnx2pt.py, BatchNorm re-estimated from data).
OUT: arch.json, charset.json, train.jsonl (one JSON line per epoch), last.pt (resume: re-run the same command), best.pt
(best val line accuracy). Then: python train_ben/export.py OUT.
"""
import argparse, json, os, random, shutil, sys, time

import cv2
import numpy as np
import torch
import torch.nn as nn
from rapidfuzz.distance import Levenshtein

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crnn as C   # noqa: E402


def load_dir(spec, cmap):
    d, sep, n = spec.rpartition(':')
    if not sep or not n.isdigit():
        d, n = spec, '0'
    rows = [json.loads(l) for l in open(os.path.join(d, 'labels.jsonl'), encoding='utf-8') if l.strip()]
    kept, cnt = C.filter_labels(rows, cmap)
    base = d if kept and os.path.exists(os.path.join(d, kept[0]['img'])) else os.path.join(d, 'lines')
    return dict(dir=d, n=int(n), rows=[dict(path=os.path.join(base, r['img']), text=r['text'], field=r.get('field') or '?') for r in kept],
                total=len(rows), dropped=cnt)


class Batches(torch.utils.data.Dataset):
    """One item = one whole batch (x, targets, target lengths, crop widths); images read and augmented in the loader workers."""
    def __init__(s, batches, cmap, aug, stamp=0.0):
        s.b, s.cmap, s.aug, s.stamp = batches, cmap, aug, stamp

    def __len__(s):
        return len(s.b)

    def __getitem__(s, j):
        xs, ts = [], []
        for r in s.b[j]:
            im = cv2.imread(r['path'], cv2.IMREAD_GRAYSCALE)
            if im is None or min(im.shape) < 4 or max(im.shape) > 4000:
                continue
            pad = 5
            if s.aug:
                im, pad = C.augment(im, random, s.stamp)
            xs.append(C.to_input(im, pad)); ts.append(r)
        if not xs:   # all unreadable: one blank line with label ' '
            xs, ts = [np.zeros((C.H, 16), np.float32)], [dict(text=' ', field='?')]
        y = [s.cmap[c] for r in ts for c in r['text']]
        return (torch.from_numpy(C.pad_batch(xs)), torch.tensor(y, dtype=torch.long), torch.tensor([len(r['text']) for r in ts]),
                torch.tensor([x.shape[1] for x in xs]), [r['text'] for r in ts], [r['field'] for r in ts])


def _wi(_):
    cv2.setNumThreads(1); torch.set_num_threads(1)


def loader(batches, cmap, aug, workers, stamp=0.0):
    return torch.utils.data.DataLoader(Batches(batches, cmap, aug, stamp), batch_size=None, shuffle=False, num_workers=workers,
                                       prefetch_factor=4 if workers else None, worker_init_fn=_wi, pin_memory=torch.cuda.is_available())


def epoch_batches(specs, bs, rnd):
    """Lines of this epoch, in batches of similar text length (less padding); batch order random."""
    tr = []
    for s in specs:
        tr += rnd.sample(s['rows'], s['n']) if 0 < s['n'] < len(s['rows']) else list(s['rows'])
    rnd.shuffle(tr)
    chunks = [sorted(tr[i:i + bs * 64], key=lambda r: len(r['text'])) for i in range(0, len(tr), bs * 64)]
    bl = [c[i:i + bs] for c in chunks for i in range(0, len(c), bs)]
    bl = [b for b in bl if len(b) == bs] or bl[:1]
    rnd.shuffle(bl)
    return bl


def evaluate(m, dl, charset, dev):
    m.eval(); ed = n = ok = 0; F = {}
    with torch.no_grad():
        for x, _, _, ws, texts, fields in dl:
            for p, t, f in zip(C.decode_batch(m(x.to(dev)).float().cpu().numpy(), ws.tolist(), charset), texts, fields):
                e = Levenshtein.distance(p, t); ed += e; n += len(t); ok += p == t
                a = F.setdefault(f, [0, 0, 0, 0]); a[0] += p == t; a[1] += 1; a[2] += e; a[3] += len(t)
    m.train()
    lines = sum(a[1] for a in F.values())
    return dict(val_cer=round(100 * ed / max(1, n), 3), val_acc=round(100 * ok / max(1, lines), 2), val_lines=lines,
                fields={k: dict(acc=round(100 * a[0] / a[1], 2), cer=round(100 * a[2] / max(1, a[3]), 3), n=a[1]) for k, a in sorted(F.items())})


def bn_calibrate(m, dl, dev, n_batches=20):
    """After an ONNX init (BN folded into the convs, BN = identity): set each BN to the statistics of its input, with
    weight = std and bias = mean, so it stays ~identity in eval AND in train mode (batch statistics)."""
    bns = [x for x in m.cnn if isinstance(x, nn.BatchNorm2d)]; acc = {i: [] for i in range(len(bns))}
    hs = [b.register_forward_hook(lambda mod, inp, out, i=i: acc[i].append((inp[0].mean((0, 2, 3)), inp[0].var((0, 2, 3)))))
          for i, b in enumerate(bns)]
    m.eval()
    with torch.no_grad():
        for k, (x, *_r) in enumerate(dl):
            if k >= n_batches:
                break
            m(x.to(dev))
    for h in hs:
        h.remove()
    for i, b in enumerate(bns):
        mu = torch.stack([a[0] for a in acc[i]]).mean(0); var = torch.stack([a[1] for a in acc[i]]).mean(0)
        b.running_mean.copy_(mu); b.running_var.copy_(var); b.weight.data.copy_((var + b.eps).sqrt()); b.bias.data.copy_(mu)
    m.train()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True); ap.add_argument('--val', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--size', default='base', choices=sorted(C.WIDTHS)); ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--bs', type=int, default=128); ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--init', default=''); ap.add_argument('--amp', action='store_true')
    ap.add_argument('--workers', type=int, default=min(16, (os.cpu_count() or 2) - 1))
    ap.add_argument('--stamp', type=float, default=0.05, help='probability of a grey stamp overlay')
    ap.add_argument('--val-max', type=int, default=6000); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--charset', default=C.CHARSET)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    charset = C.load_charset(a.charset); cmap = {c: i + 1 for i, c in enumerate(charset)}
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    amp = a.amp and dev == 'cuda'
    logf = open(os.path.join(a.out, 'train.jsonl'), 'a')

    def log(**kw):
        kw = dict(t=time.strftime('%Y-%m-%dT%H:%M:%S'), **kw); s = json.dumps(kw, ensure_ascii=False)
        print(s, flush=True); logf.write(s + '\n'); logf.flush()

    specs = [load_dir(s, cmap) for s in a.data.split(',')]
    for s in specs:
        log(event='data', dir=s['dir'], lines=s['total'], kept=len(s['rows']), dropped=s['dropped'], per_epoch=s['n'] or len(s['rows']))
    val = load_dir(a.val, cmap); log(event='data', dir=val['dir'], lines=val['total'], kept=len(val['rows']), dropped=val['dropped'], val=True)
    vr = val['rows'][:]; random.Random(1).shuffle(vr); vr = sorted(vr[:a.val_max], key=lambda r: len(r['text']))
    vdl = loader([vr[i:i + 128] for i in range(0, len(vr), 128)], cmap, False, min(a.workers, 4))

    shutil.copy(a.charset, os.path.join(a.out, 'charset.json'))
    json.dump(dict(size=a.size, H=C.H, n_out=len(charset) + 1, args=vars(a)), open(os.path.join(a.out, 'arch.json'), 'w'), indent=1)
    random.seed(a.seed); torch.manual_seed(a.seed)
    m = C.make_crnn(a.size, len(charset) + 1).to(dev)
    per_epoch = sum(s['n'] or len(s['rows']) for s in specs)
    steps = a.epochs * max(1, per_epoch // a.bs)
    opt = torch.optim.AdamW(m.parameters(), a.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.05 if a.init else 0.1)   # warmup + cosine
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    ep0, best, ck = 0, -1.0, os.path.join(a.out, 'last.pt')
    if os.path.exists(ck):
        S = torch.load(ck, map_location=dev, weights_only=False)
        m.load_state_dict(S['model']); opt.load_state_dict(S['opt']); sch.load_state_dict(S['sch']); scaler.load_state_dict(S['scaler'])
        ep0, best = S['epoch'] + 1, S['best']; log(event='resume', epoch=ep0, best=best)
    elif a.init:
        if a.init.endswith('.onnx') or os.path.isdir(a.init):
            from onnx2pt import convert
            size, sd = convert(a.init)
            assert size == a.size, f'--init is size {size}, --size is {a.size}'
            m.load_state_dict(sd); bn_calibrate(m, vdl, dev)
        else:
            S = torch.load(a.init, map_location=dev, weights_only=False); m.load_state_dict(S.get('model', S))
        log(event='init', src=a.init, **evaluate(m, vdl, charset, dev))
    log(event='start', size=a.size, params=sum(p.numel() for p in m.parameters()), steps=steps, dev=dev, amp=amp, per_epoch=per_epoch)
    ctc = nn.CTCLoss(zero_infinity=True)
    for ep in range(ep0, a.epochs):
        rnd = random.Random(a.seed * 1000 + ep)
        dl = loader(epoch_batches(specs, a.bs, rnd), cmap, True, a.workers, a.stamp)
        te, nl, lsum, k = time.time(), 0, 0.0, 0
        for x, y, yl, ws, *_r in dl:
            x = x.to(dev, non_blocking=True)
            with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                lo = m(x)
            lo = lo.float()
            il = torch.clamp(ws // 4 + 1, max=lo.shape[1])   # frames the engine decodes (it trims at width // 4 + 1)
            loss = ctc(lo.log_softmax(-1).permute(1, 0, 2), y, il, yl)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(m.parameters(), 5); scaler.step(opt); scaler.update()
            if sch.last_epoch + 1 < sch.total_steps:   # a resume with more --epochs keeps the old schedule (lr ~0)
                sch.step()
            nl += len(yl); lsum += loss.item(); k += 1
            if k % 500 == 0:
                print(json.dumps(dict(event='step', epoch=ep, k=k, loss=round(lsum / k, 4), lines_s=round(nl / (time.time() - te)))), flush=True)
        dt = time.time() - te
        ev = evaluate(m, vdl, charset, dev)
        if ev['val_acc'] > best:
            best = ev['val_acc']; torch.save(m.state_dict(), os.path.join(a.out, 'best.pt'))
        torch.save(dict(model=m.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), scaler=scaler.state_dict(), epoch=ep, best=best),
                   ck + '.tmp'); os.replace(ck + '.tmp', ck)
        log(event='epoch', epoch=ep, loss=round(lsum / max(1, k), 4), lr=round(sch.get_last_lr()[0], 7), lines=nl,
            lines_s=round(nl / dt, 1), epoch_s=round(dt, 1), best_acc=best, **ev)
    log(event='done', best_acc=best)


if __name__ == '__main__':
    main()
