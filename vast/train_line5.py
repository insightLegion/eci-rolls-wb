"""Train an INDEPENDENT line reader on a Vast GPU (2026-11-28) to take Tesseract's place as the 5th voter on the line crops
(eci_ocr ECI_LINE5_CRNN). Why: CRNNs of the j5r2 lineage in that place let 2-4x the silent errors through (they agree with the
voters on the same wrong names); Tesseract is independent but is 87 % of a GPU box's CPU. So this model differs on purpose:
  - architecture: ResNet-style CNN (width /4, height /16) + Transformer encoder (not VGG + BiLSTM),
  - training: from scratch on labels only (no teacher, no distillation, no init),
  - input: the production preparation (pad 5 white, cubic resize to height 48, width <= 800, invert, /255), so it plugs into
    gpu_crnn.py unchanged; output 'y' [b, w/4, classes], blank 0, charset of j5r2_s11x0 (139, with brackets).
Data: the line fields (line0-3) of c11.tar, ger8_auto.tar, ger8_hard.tar (all UP). Gold EPICs dropped (job5 gold, gold_mp,
ger2024 exclude_epics); the gold sets are other states (Bihar, Himachal, Haryana, MP) plus UP supplements: held out.
  python train_line5.py --tars /root/data/c11.tar,... --charset charset.json --exclude excl.json --out /root/l5tx --epochs 8
"""
import argparse, hashlib, io, json, math, os, random, re, tarfile, time
import multiprocessing as mp
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--tars', required=True); ap.add_argument('--charset', required=True); ap.add_argument('--exclude', required=True)
ap.add_argument('--out', required=True); ap.add_argument('--epochs', type=int, default=8); ap.add_argument('--bs', type=int, default=96)
ap.add_argument('--lr', type=float, default=6e-4); ap.add_argument('--d', type=int, default=256); ap.add_argument('--layers', type=int, default=4)
ap.add_argument('--procs', type=int, default=16); ap.add_argument('--seed', type=int, default=7)
ap.add_argument('--height', type=int, default=48, choices=[48, 96], help='input height (96: the small marks keep more pixels)')
ap.add_argument('--targets', default='', help="tess_label.py output: train on Tesseract's readings instead of the labels")
ap.add_argument('--export-only', action='store_true', help='load OUT/best.pt and write OUT/crnn.onnx (no data, no training)')
a = ap.parse_args()
H = a.height
os.makedirs(a.out, exist_ok=True)
logf = open(os.path.join(a.out, 'train.log'), 'a')


def log(*x):
    s = time.strftime('%H:%M:%S ') + ' '.join(str(v) for v in x); print(s, flush=True); logf.write(s + '\n'); logf.flush()


TG = {}
if a.targets:     # targets = Tesseract's raw readings (no cleaning: the reader must reproduce Tesseract); charset from them
    import collections
    cc = collections.Counter()
    for l in open(a.targets, encoding='utf-8'):
        r = json.loads(l); TG[(r['tar'], r['img'])] = r['text']; cc.update(r['text'])
    CH = sorted(c for c, k in cc.items() if k >= 20)
    json.dump(CH, open(a.charset, 'w'), ensure_ascii=False)
else:
    CH = json.load(open(a.charset))
CMAP = {c: i + 1 for i, c in enumerate(CH)}
XE = set(json.load(open(a.exclude)))
FIELDS = {'line0', 'line1', 'line2', 'line3'}


def clean(t): return t.replace('ऎ', 'ऐ')
def ambiguous(t): return bool(re.search(r'(^|[\s:])र[षचतद]', t))     # 2027 text layer maps the ऋ glyph to र


def prep(png):
    """eci_ocr Engines._crnn_batch / _crnn_remote preparation -> uint8 (255 - resized) [48, w]."""
    import cv2
    im = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
    if im is None or im.size == 0: return None
    im = cv2.copyMakeBorder(im, 5, 5, 5, 5, cv2.BORDER_CONSTANT, value=255)
    w = min(800 * H // 48, max(8, int(im.shape[1] * H / im.shape[0])))
    return 255 - cv2.resize(im, (w, H), interpolation=cv2.INTER_CUBIC)


def load_tar(path):
    t = tarfile.open(path)
    lab = None
    for m in t:
        if m.name.endswith('labels.jsonl'):
            lab = [json.loads(l) for l in t.extractfile(m).read().decode().splitlines() if l.strip()]; break
    keep = {}
    tn = os.path.basename(path)
    for r in lab:
        if r.get('field') not in FIELDS or r.get('epic') in XE: continue
        if TG:
            tx = TG.get((tn, os.path.basename(r['img'])))
            if tx is None or not all(c in CMAP for c in tx): continue
        else:
            tx = clean(r['text'])
            if ambiguous(tx) or not tx or not all(c in CMAP for c in tx): continue
        keep[os.path.basename(r['img'])] = (tx, r.get('split'), r.get('epic') or r['img'])
    t = tarfile.open(path)
    items = []
    for m in t:
        b = os.path.basename(m.name)
        if b in keep and m.isfile():
            tx, sp, ep = keep[b]
            items.append((t.extractfile(m).read(), tx, sp, ep))
    return items


def _prep_item(it):
    png, tx, sp, ep = it
    x = prep(png)
    if x is None: return None
    val = (sp == 'val') if sp else (int(hashlib.md5(str(ep).encode()).hexdigest(), 16) % 20 == 0)
    return x, [CMAP[c] for c in tx], val


def main():
    import torch, torch.nn as nn, torch.nn.functional as F
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    cache = os.path.join(a.out, 'data.npz')
    if a.export_only:
        X, Y, V = [np.zeros((H, 8), np.uint8)], [np.array([1], np.int16)], np.array([True])
    elif os.path.exists(cache):
        z = np.load(cache, allow_pickle=True); X, Y, V = list(z['X']), list(z['Y']), z['V']
    else:
        X, Y, V = [], [], []
        for p in a.tars.split(','):
            t0 = time.time(); items = load_tar(p)
            with mp.Pool(a.procs) as pool:
                for r in pool.imap(_prep_item, items, chunksize=256):
                    if r is None: continue
                    X.append(r[0]); Y.append(np.array(r[1], np.int16)); V.append(r[2])
            log(p, 'lines kept', len(items), 'total', len(X), f'{time.time() - t0:.0f} s')
        V = np.array(V)
        ox = np.empty(len(X), dtype=object); oy = np.empty(len(Y), dtype=object)
        for i in range(len(X)): ox[i] = X[i]; oy[i] = Y[i]     # np.array(list) would try to broadcast same-height arrays
        np.savez(cache, X=ox, Y=oy, V=V)
    tr = [i for i in range(len(X)) if not V[i]]; va = [i for i in range(len(X)) if V[i]][:8000]
    log('train', len(tr), 'val', len(va), 'classes', len(CH) + 1)
    dev = 'cuda'

    class Res(nn.Module):
        def __init__(s, i, o, st):
            super().__init__()
            s.c1 = nn.Conv2d(i, o, 3, st, 1, bias=False); s.b1 = nn.BatchNorm2d(o)
            s.c2 = nn.Conv2d(o, o, 3, 1, 1, bias=False); s.b2 = nn.BatchNorm2d(o)
            s.sk = nn.Sequential(nn.Conv2d(i, o, 1, st, bias=False), nn.BatchNorm2d(o)) if (i != o or st != 1) else nn.Identity()
        def forward(s, x): return F.relu(s.b2(s.c2(F.relu(s.b1(s.c1(x))))) + s.sk(x))

    class TxReader(nn.Module):
        """ResNet CNN: H 48 -> 3, W -> W/4; height collapsed by a (3,1) conv; Transformer encoder over the W/4 frames."""
        def __init__(s, n, d, L):
            super().__init__()
            s.cnn = nn.Sequential(nn.Conv2d(1, 32, 3, 1, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(True),
                                  Res(32, 64, (2, 2)), Res(64, 64, 1), Res(64, 128, (2, 2)), Res(128, 128, 1),
                                  Res(128, 192, (2, 1)), Res(192, d, (2, 1)),
                                  *([Res(d, d, (2, 1))] if H == 96 else []),      # H 96: one more height halving -> 3
                                  nn.Conv2d(d, d, (3, 1)), nn.BatchNorm2d(d), nn.ReLU(True))
            s.pos = nn.Parameter(torch.zeros(1, 256 * H // 48, d)); nn.init.normal_(s.pos, std=0.02)
            el = nn.TransformerEncoderLayer(d, 4, 4 * d, 0.1, batch_first=True, norm_first=True)
            s.enc = nn.TransformerEncoder(el, L, enable_nested_tensor=False)
            s.fc = nn.Linear(d, n)
        def forward(s, x):
            f = s.cnn(x).squeeze(2).transpose(1, 2)            # [b, T, d], T = W/4
            T = f.shape[1]
            pos = s.pos[:, :T] if T <= s.pos.shape[1] else F.interpolate(s.pos.transpose(1, 2), size=T, mode='linear').transpose(1, 2)
            return s.fc(s.enc(f + pos))                          # logits [b, T, classes]

    model = TxReader(len(CH) + 1, a.d, a.layers).to(dev)
    log('params', sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps_ep = len(tr) // a.bs; total = max(1, steps_ep * a.epochs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total, pct_start=0.06)
    scaler = torch.amp.GradScaler()
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    widths = np.array([X[i].shape[1] for i in range(len(X))])

    def batch(ids, aug):
        W = (max(widths[i] for i in ids) + 3) // 4 * 4
        xb = np.zeros((len(ids), 1, H, W), np.uint8)
        for k, i in enumerate(ids):
            x = X[i]
            if aug and random.random() < 0.5:     # width jitter (print scale)
                import cv2
                w2 = int(min(800 * H // 48, max(8, x.shape[1] * random.uniform(0.85, 1.15)))); x = cv2.resize(x, (w2, H), interpolation=cv2.INTER_CUBIC)
                if w2 > W - 0: x = x[:, :W]
            xb[k, 0, :, :x.shape[1]] = x
        t = torch.from_numpy(xb).to(dev, non_blocking=True).float() / 255.0
        if aug:     # GPU augmentation: contrast/brightness, blur, ink thickness, noise
            b = t.shape[0]
            g = torch.empty(b, 1, 1, 1, device=dev)
            t = (t * g.uniform_(0.7, 1.15) + torch.empty_like(g).uniform_(-0.05, 0.08)).clamp(0, 1)
            m = (torch.rand(b, device=dev) < 0.2).view(b, 1, 1, 1)
            t = torch.where(m, F.avg_pool2d(t, 3, 1, 1), t)
            m = (torch.rand(b, device=dev) < 0.15).view(b, 1, 1, 1)     # thicker ink (ink is high after the invert)
            t = torch.where(m, F.max_pool2d(F.pad(t, (0, 1, 0, 1)), 2, 1), t)
            t = (t + torch.randn_like(t) * 0.03 * (torch.rand(b, 1, 1, 1, device=dev) < 0.3)).clamp(0, 1)
        return t

    def tgt(ids):
        ys = [torch.from_numpy(Y[i].astype(np.int64)) for i in ids]     # an empty target (Tesseract read nothing) is allowed
        return torch.cat(ys), torch.tensor([len(y) for y in ys])

    def decode(lg):
        out = []
        for seq in lg.argmax(-1).cpu().numpy():
            s, prev = [], 0
            for k in seq:
                if k != prev and k != 0: s.append(CH[k - 1])
                prev = k
            out.append(''.join(s))
        return out

    def evaluate():
        model.eval(); ok = n = 0
        order = sorted(va, key=lambda i: widths[i])
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            for j in range(0, len(order), 128):
                ids = order[j:j + 128]; lg = model(batch(ids, False)).float()
                for i, p in zip(ids, decode(lg)):
                    ok += p == ''.join(CH[k - 1] for k in Y[i]); n += 1
        model.train(); return ok / max(1, n)

    best = json.load(open(os.path.join(a.out, 'arch.json'))).get('best_val_line_exact', 0) if a.export_only and \
        os.path.exists(os.path.join(a.out, 'arch.json')) else 0
    step = 0; t0 = time.time()
    for ep in range(0 if a.export_only else a.epochs):
        order = sorted(tr, key=lambda i: widths[i] + random.uniform(-30, 30))       # width buckets, shuffled between buckets
        bl = [order[j:j + a.bs] for j in range(0, len(order) - a.bs + 1, a.bs)]; random.shuffle(bl)
        for ids in bl:
            x = batch(ids, True); y, yl = tgt(ids)
            with torch.autocast('cuda', dtype=torch.float16):
                lg = model(x)
            lp = F.log_softmax(lg.float(), -1).transpose(0, 1)
            il = torch.full((len(ids),), lp.shape[0], dtype=torch.long)
            loss = ctc(lp, y, il, yl)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step(); step += 1
            if step % 500 == 0: log(f'ep {ep} step {step}/{total} loss {loss.item():.4f} lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f} s')
        acc = evaluate(); log(f'epoch {ep} val line exact {acc:.4f}')
        if acc > best:
            best = acc; torch.save(model.state_dict(), os.path.join(a.out, 'best.pt'))
    model.load_state_dict(torch.load(os.path.join(a.out, 'best.pt'))); model.eval().float().cpu()

    class ExpLayer(nn.Module):
        """nn.TransformerEncoderLayer (norm_first, relu, eval) with explicit dynamic reshapes: the traced export of
        nn.MultiheadAttention baked the dummy input's sequence length into a Reshape (runs failed at other widths)."""
        def __init__(s, l):
            super().__init__(); s.l = l; s.h = l.self_attn.num_heads
        def forward(s, x):
            l = s.l; d = x.shape[-1]; dh = d // s.h
            y = l.norm1(x)
            qkv = F.linear(y, l.self_attn.in_proj_weight, l.self_attn.in_proj_bias)
            q, k, v = qkv.chunk(3, dim=-1)
            sh = lambda t: t.reshape(t.size(0), -1, s.h, dh).transpose(1, 2)
            q, k, v = sh(q), sh(k), sh(v)
            att = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(dh), dim=-1) @ v
            att = att.transpose(1, 2).reshape(x.size(0), -1, d)
            x = x + l.self_attn.out_proj(att)
            return x + l.linear2(F.relu(l.linear1(l.norm2(x))))

    class ExpModel(nn.Module):
        def __init__(s, m):
            super().__init__(); s.m = m; s.layers = nn.ModuleList(ExpLayer(l) for l in m.enc.layers)
        def forward(s, x):
            f = s.m.cnn(x).squeeze(2).transpose(1, 2)
            f = f + s.m.pos[:, :f.shape[1]]
            for l in s.layers: f = l(f)
            return s.m.fc(f)

    em = ExpModel(model).eval()
    with torch.no_grad():
        for b, w in ((3, 200), (64, 800), (1, 8)):
            xx = torch.rand(b, 1, H, w)
            dif = (em(xx) - model(xx)).abs().max().item()
            log(f'export module vs torch model b={b} w={w}: max abs diff {dif:.2e}')
            assert dif < 1e-3
    torch.onnx.export(em, torch.zeros(2, 1, H, 320), os.path.join(a.out, 'crnn.onnx'), input_names=['x'], output_names=['y'],
                      dynamic_axes={'x': {0: 'b', 3: 'w'}, 'y': {0: 'b', 1: 't'}}, opset_version=17, dynamo=False)
    try:
        import onnxruntime as ort
        se = ort.InferenceSession(os.path.join(a.out, 'crnn.onnx'), providers=['CPUExecutionProvider'])
        with torch.no_grad():
            for b, w in ((3, 200), (64, 800), (1, 8), (35, 460)):
                xx = torch.rand(b, 1, H, w)
                dif = abs(se.run(None, {'x': xx.numpy()})[0] - model(xx).numpy()).max()
                log(f'onnx vs torch b={b} w={w}: max abs diff {dif:.2e}')
    except ImportError:
        log('onnxruntime not installed: ONNX not checked here')
    json.dump(CH, open(os.path.join(a.out, 'charset.json'), 'w'), ensure_ascii=False)
    json.dump({'arch': 'resnet+transformer', 'd': a.d, 'layers': a.layers, 'H': H, 'epochs': a.epochs, 'best_val_line_exact': best,
               'tars': a.tars, 'kd': 0, 'init': None}, open(os.path.join(a.out, 'arch.json'), 'w'))
    log('done; best val line exact', best)


if __name__ == '__main__':
    main()
