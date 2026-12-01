"""job4 ROUND 3 copy (2026-11-25, app job4-r3, runs job4_r3_*): r2b trainer unchanged (one DataLoader, gc.freeze, resume ckpt).

job4 ROUND 2 copy (2026-11-25, app job4-r2, runs job4_r2_*): boost trainer + input height option (height=32|48,
from train/job4_crnn.py) + KD only from a teacher of the same height.

BOOST copy (2026-11-25, app job4-boost, runs job4_boost_*; built by make_boost.py from train/job4_crnn.py): v2 + torch 2.9.1
pinned, opencv<5, H100/A100/L40S, 1 thread per loader worker, pinned memory, unreadable/huge crops dropped, per-field filter
(fields=epic+serial), size xl, speed log, stamp2 augmentation (UNDER ADJUDICATION stamp over the line and an empty tail).

job4 (English SIR, no SSR hints): train / fine-tune English CRNN-CTC line readers on Modal GPUs (2026-11-25).

Deploy once, then spawn runs (detached, survive the client):
  modal deploy job4_crnn.py                      (app 'job4-crnn')
  python spawn.py RUN key=value ...              (Function.from_name('job4-crnn', 'train').spawn(...))

Same model family as bench2/train/modal_crnn.py (7 conv blocks, BiLSTM, CTC, input height 48, ONNX in 'x' out 'y' logits) so
eci_ocr.py loads the result unchanged. Differences:
  - fixed English charset = printable ASCII (95 symbols incl. space): every job4 model shares it (fine-tune / distillation
    without charset surgery). Lines with other characters (Tamil, a-umlaut in a few 2027 lines) are dropped.
  - data = several tars from the eci-crnn volume, 'name:n' = n random lines of that tar per epoch (0 = all).
  - gold safety: lines whose (state, ac) is an English gold AC (eng_gold_acs.json, uploaded as /vol/job4/gold_acs.json) or
    whose EPIC is a gold EPIC are dropped (2027 tars never had them; synthetic lines have state 'SYN').
  - sizes: base, big, 3q (3/4 width), half (1/2 width).
  - init: start from another run's best.pt (same size) = fine-tune.
  - kd: optional teacher run for distillation (KL per frame, temperature T), same charset (all job4 models).
Validation: per tar, 1/20 of lines by EPIC hash (never trained on), CER and line accuracy per field.
Output: /vol/out/<run>/{best.pt, crnn.onnx, charset.json, arch.json, train.log}.
"""
import json, os, time
import modal

app = modal.App(os.environ.get('JOB4_APP', 'job4-r3'))
vol = modal.Volume.from_name('eci-crnn', create_if_missing=True)
image = modal.Image.debian_slim(python_version='3.12').pip_install('torch==2.9.1', 'opencv-python-headless<5', 'numpy', 'onnx', 'onnxscript', 'rapidfuzz')

H = 48
CHARS = [chr(c) for c in range(32, 127)]           # printable ASCII; index 0 = CTC blank
WIDTHS = {'base': (64, 128, 256, 384, 256, 2), 'big': (96, 192, 384, 512, 384, 3), '3q': (48, 96, 192, 288, 192, 2),
          'half': (32, 64, 128, 192, 128, 2), 'xl': (128, 256, 512, 640, 512, 3)}


def make_crnn(size='base', height=48):
    import torch.nn as nn
    c1, c2, c3, c4, hid, nl = WIDTHS[size]
    last = (3, 1) if height == 48 else (2, 1)   # 48/2/2/2/2/3 = 1, 32/2/2/2/2/2 = 1

    class CRNN(nn.Module):
        def __init__(s, n):
            super().__init__()
            def blk(i, o, pool): return [nn.Conv2d(i, o, 3, 1, 1), nn.BatchNorm2d(o), nn.ReLU(True)] + ([nn.MaxPool2d(pool)] if pool else [])
            s.cnn = nn.Sequential(*blk(1, c1, (2, 2)), *blk(c1, c2, (2, 2)), *blk(c2, c3, None), *blk(c3, c3, (2, 1)),
                                  *blk(c3, c4, None), *blk(c4, c4, (2, 1)), *blk(c4, c4, last))
            s.rnn = nn.LSTM(c4, hid, num_layers=nl, bidirectional=True, batch_first=True, dropout=0.2 if nl > 1 else 0.0)
            s.fc = nn.Linear(2 * hid, n)

        def forward(s, x):
            f = s.cnn(x).squeeze(2).permute(0, 2, 1)
            return s.fc(s.rnn(f)[0])
    return CRNN


def _train(run: str, data: str = 'eng_2027.tar:0', size: str = 'base', epochs: int = 12, bs: int = 64, lr: float = 1e-3,
          init: str = '', teacher: str = '', kd: float = 0.0, temp: float = 2.0, seed: int = 0, workers: int = 28,
          stamp_p: float = 0.05, aug_scale: str = '0.7,1.15', amp: bool = True, bucket: bool = True, fields: str = '', stamp2: float = 0.0, height: int = 48):
    global H
    H = height
    import cv2, numpy as np, random, torch, torch.nn as nn, hashlib, zlib
    from rapidfuzz.distance import Levenshtein
    random.seed(seed); torch.manual_seed(seed)
    out = f'/vol/out/{run}'; os.makedirs(out, exist_ok=True)
    logf = open(f'{out}/train.log', 'a')

    def mem():   # r2 debug: RSS of all processes (MB) + cgroup memory.current (if visible) + /tmp usage
        tot = 0
        for d in os.listdir('/proc'):
            if d.isdigit():
                try: tot += int(open(f'/proc/{d}/status').read().split('VmRSS:')[1].split()[0])
                except Exception: pass
        cg = ''
        for f in ('/sys/fs/cgroup/memory.current', '/sys/fs/cgroup/memory/memory.usage_in_bytes'):
            try: cg = round(int(open(f).read()) / 2**20); break
            except Exception: pass
        st = os.statvfs('/tmp'); tmpu = round((st.f_blocks - st.f_bfree) * st.f_frsize / 2**20)
        return f'rss_all_mb {round(tot / 1024)} cgroup_mb {cg} tmp_used_mb {tmpu}'

    def log(*a):
        s = ' '.join(str(x) for x in a); print(s, flush=True); logf.write(s + '\n'); logf.flush()
    args = dict(run=run, data=data, size=size, epochs=epochs, bs=bs, lr=lr, init=init, teacher=teacher, kd=kd, temp=temp, seed=seed,
                stamp_p=stamp_p, aug_scale=aug_scale, amp=amp, bucket=bucket, fields=fields, stamp2=stamp2, height=height)
    log('args', json.dumps(args))
    cmap = {c: i + 1 for i, c in enumerate(CHARS)}
    G = json.load(open('/vol/job4/gold_acs.json'))['acs']
    gold_ac = {(st, int(a)) for st, v in G.items() for a in v}
    gold_ep = set(json.load(open('/vol/job4/gold_epics.json'))) if os.path.exists('/vol/job4/gold_epics.json') else set()
    log('gold ACs', len(gold_ac), 'gold EPICs', len(gold_ep))
    specs = []
    for k, spec in enumerate(data.split(',')):
        name, n = spec.rsplit(':', 1)
        d = f'/tmp/{run}_d{k}'; os.makedirs(d, exist_ok=True)   # eng-lowres: own dir per run (parallel runs on one box)
        t0 = time.time(); os.system(f'tar -xf /vol/{name} -C {d}')
        L = [json.loads(l) for l in open(f'{d}/labels.jsonl')]
        n0 = len(L)
        L = [r for r in L if (r.get('state'), int(r.get('ac') or 0)) not in gold_ac and r.get('epic') not in gold_ep]
        n1 = len(L)
        if fields: L = [r for r in L if r.get('field') in fields.split('+')]   # boost: per-field models (e.g. epic+serial)
        L = [dict(img=r['img'], text=r['text'], field=r.get('field'), epic=r.get('epic'), d=d) for r in L if r['text'] and all(c in cmap for c in r['text'])]   # r2: slim records
        hv = lambda r: int(hashlib.md5(str(r.get('epic') or r['img']).encode()).hexdigest(), 16) % 20 == 0
        va = [r for r in L if hv(r)]; tr = [r for r in L if not hv(r)]
        random.Random(1).shuffle(va); va = va[:6000]
        log(f'data {name}: lines {n0}, gold-dropped {n0 - n1}, off-charset {n1 - len(L)}, train {len(tr)}, val {len(va)}, '
            f'per epoch {n or len(tr)}, untar {time.time() - t0:.0f}s')
        specs.append((name, int(n), tr, va))

    s0, s1 = [float(x) for x in aug_scale.split(',')]

    def prep(im, aug):
        if aug:
            if random.random() < 0.6:
                f = random.uniform(s0, s1); dw, dh = max(4, round(im.shape[1] * f)), max(4, round(im.shape[0] * f))
                im = cv2.resize(im, (dw, dh), interpolation=random.choice([cv2.INTER_AREA, cv2.INTER_LINEAR]))
            if random.random() < 0.4:
                q = random.randint(25, 90); ok, buf = cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, q]); im = cv2.imdecode(buf, 0) if ok else im
            if random.random() < 0.2: im = cv2.GaussianBlur(im, (3, 3), random.uniform(0.3, 0.9))
            if random.random() < 0.15:
                k = np.ones((2, 2), np.uint8); im = cv2.erode(im, k) if random.random() < 0.5 else cv2.dilate(im, k)
            im = np.clip(im.astype(np.float32) * random.uniform(0.85, 1.15) + random.uniform(-20, 20), 0, 255).astype(np.uint8)
        if aug and random.random() < stamp_p:   # stamp (DELETED / UNDER ADJUDICATION): big grey rotated letters crossing the line
            hh, ww = im.shape; sc = hh * 2.5 / 22.0
            cw, ch = int(ww * 1.6) + 40, hh * 6
            st = np.full((ch, cw), 255, np.uint8)
            word = random.choice(['DELETED', 'UNDER ADJUDICATION', 'SHIFTED', 'DEAD'])
            cv2.putText(st, word, (random.randint(0, max(1, cw // 4)), ch // 2 + int(10 * sc)), cv2.FONT_HERSHEY_SIMPLEX, sc,
                        random.randint(90, 170), max(1, int(2 * sc)), cv2.LINE_AA)
            M = cv2.getRotationMatrix2D((cw / 2, ch / 2), random.uniform(-40, 40), 1.0)
            st = cv2.warpAffine(st, M, (cw, ch), borderValue=255)
            y0 = random.randint(0, ch - hh); x0 = random.randint(0, cw - ww)
            im = np.minimum(im, st[y0:y0 + hh, x0:x0 + ww])
        if aug and stamp2 and random.random() < stamp2:   # boost stamp2: SIR 'UNDER ADJUDICATION' pages (gold S25 part 144: 45 of 54
            # name errors of the best model = stamp ink right of the text read as letters). Blurred bold grey letters 1-2.2x the
            # line height, rotated, crossing the line AND an empty tail right of it (eci_ocr's crop keeps stamp ink there).
            hh, ww = im.shape
            if random.random() < 0.7:
                im = cv2.copyMakeBorder(im, 0, 0, 0, int(ww * random.uniform(0.05, 0.9)) + 4, cv2.BORDER_CONSTANT, value=255)
            if random.random() < 0.3:
                t, b = random.randint(0, hh // 3), random.randint(0, hh // 3)
                im = cv2.copyMakeBorder(im, t, b, 0, 0, cv2.BORDER_CONSTANT, value=255)
            hh, ww = im.shape
            word = random.choice(['UNDER', 'ADJUDICATION', 'UNDER ADJUDICATION', 'ADJUDICATION', 'DELETED', 'SHIFTED', 'DEAD'])
            lh = hh * random.uniform(1.0, 2.2); sc = lh / 22.0; th = max(1, int(sc * random.uniform(1.5, 3.5)))
            cw, ch = ww + 2 * hh, hh * 5   # canvas around the crop; the word crosses the crop window
            st = np.full((ch, cw), 255, np.uint8)
            org = (hh + random.randint(-int(lh * 4), max(1, int(ww * 0.7))), ch // 2 + int(lh / 2) + random.randint(-hh, hh))
            cv2.putText(st, word, org, random.choice([cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX]), sc, 0, th, cv2.LINE_AA)
            M = cv2.getRotationMatrix2D((org[0] + lh * 2, org[1]), random.choice([1, -1]) * random.uniform(15, 55), 1.0)
            st = cv2.warpAffine(st, M, (cw, ch), borderValue=255)
            st = cv2.GaussianBlur(st, (0, 0), random.uniform(0.6, 2.2))
            g = random.uniform(55, 165); st = (255 - (255 - st.astype(np.float32)) * (255 - g) / 255).astype(np.uint8)
            im = np.minimum(im, st[2 * hh:3 * hh, hh:hh + ww])
        p = random.randint(2, 8) if aug else 5
        im = cv2.copyMakeBorder(im, p, p, p, p, cv2.BORDER_CONSTANT, value=255)
        w = max(8, int(im.shape[1] * H / im.shape[0])); w = min(w, 800)
        im = cv2.resize(im, (w, H), interpolation=cv2.INTER_CUBIC)
        return (255 - im).astype(np.float32) / 255.0

    def batch(rs, aug, ret_rs=False):
        def rd(r):   # boost: unreadable / tiny / huge crops (a few in the tars crash cv2) -> None = line dropped from the batch
            try:
                im = cv2.imread(f"{r['d']}/lines/{r['img']}", cv2.IMREAD_GRAYSCALE)
                if im is None or min(im.shape) < 4 or max(im.shape) > 4000: return None
                return prep(im, aug)
            except Exception:
                return None
        ok = [(r, im) for r in rs for im in [rd(r)] if im is not None]
        if not ok: ok = [(dict(text=' '), np.zeros((H, 16), np.float32))]
        rs = [r for r, _ in ok]; ims = [im for _, im in ok]
        W = max(i.shape[1] for i in ims); W = (W + 3) // 4 * 4
        x = np.zeros((len(ims), 1, H, W), np.float32)
        for i, im in enumerate(ims): x[i, 0, :, :im.shape[1]] = im
        tg = [torch.tensor([cmap[c] for c in r['text']]) for r in rs]
        if ret_rs: return torch.from_numpy(x), rs
        return torch.from_numpy(x), torch.cat(tg), torch.tensor([len(t) for t in tg])

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    # several models on the same batch stream (2026-11-25: the workspace GPU limit is the bottleneck, the loader is shared):
    # size='base,3q,half' -> runs <run>_base, <run>_3q, <run>_half (init: same comma list, one per size, '' = from scratch)
    sizes = size.split(','); inits = (init.split(',') + [''] * len(sizes))[:len(sizes)] if init else [''] * len(sizes)
    M = []
    for sz, ini in zip(sizes, inits):
        rn = run if len(sizes) == 1 else f'{run}_{sz}'
        o = f'/vol/out/{rn}'; os.makedirs(o, exist_ok=True)
        json.dump(CHARS, open(f'{o}/charset.json', 'w'), ensure_ascii=False)
        json.dump(dict(args, size=sz, init=ini, H=H, group=run), open(f'{o}/arch.json', 'w'))
        m = make_crnn(sz, H)(len(CHARS) + 1).to(dev)
        if ini:
            m.load_state_dict(torch.load(f'/vol/out/{ini}/best.pt', map_location=dev)); log(rn, 'init from', ini)
        M.append(dict(run=rn, out=o, m=m, best=1e9))
    T = None
    if teacher:
        ta = json.load(open(f'/vol/out/{teacher}/arch.json')); tsz = ta.get('size', 'base')
        assert int(ta.get('H', 48)) == H, 'teacher height differs from the student height'
        T = make_crnn(tsz, H)(len(CHARS) + 1).to(dev); T.load_state_dict(torch.load(f'/vol/out/{teacher}/best.pt', map_location=dev)); T.eval()
        log('teacher', teacher, tsz, 'kd', kd, 'T', temp)
    per_epoch = sum(n or len(tr) for _, n, tr, _ in specs)
    steps = epochs * (per_epoch // bs)
    for d in M:
        d['opt'] = torch.optim.AdamW(d['m'].parameters(), lr, weight_decay=1e-4)
        d['scaler'] = torch.amp.GradScaler('cuda', enabled=amp and dev == 'cuda')
        d['sch'] = torch.optim.lr_scheduler.OneCycleLR(d['opt'], lr, total_steps=steps, pct_start=0.05 if init else 0.1)
        log(d['run'], 'params', sum(p.numel() for p in d['m'].parameters()), 'steps', steps)
    ctc = nn.CTCLoss(zero_infinity=True)

    def decode(lo):
        res = []
        for seq in lo.argmax(-1).cpu().numpy():
            s, prev = [], 0
            for k in seq:
                if k != prev and k != 0: s.append(CHARS[k - 1])
                prev = k
            res.append(''.join(s))
        return res

    def evaluate(models):
        for mm in models: mm.eval()
        res = [{} for _ in models]
        with torch.no_grad():
            for name, _, _, va in specs:
                acc = [[0, 0, 0, {}] for _ in models]
                for i in range(0, len(va), 128):
                    x, rs = batch(va[i:i + 128], False, True); x = x.to(dev)
                    for mm, A in zip(models, acc):
                        for r, p in zip(rs, decode(mm(x))):
                            A[0] += Levenshtein.distance(p, r['text']); A[1] += len(r['text']); A[2] += p == r['text']
                            f = A[3].setdefault(r.get('field', '?'), [0, 0]); f[0] += p == r['text']; f[1] += 1
                for R, A in zip(res, acc):
                    R[name] = (round(100 * A[0] / max(1, A[1]), 3), round(100 * A[2] / max(1, len(va)), 2),
                               {k: round(100 * a / b, 2) for k, (a, b) in sorted(A[3].items())})
        for mm in models: mm.train()
        return res

    if init or teacher:
        for d, ev in zip(M, evaluate([d['m'] for d in M])): log(d['run'], 'before', json.dumps(ev))
        if T is not None: log('teacher', json.dumps(evaluate([T])[0]))
    t0 = time.time(); step = 0; ep0 = 0
    ck = f'/vol/out/{run}_ckpt.pt'   # r2: resume after a container restart (Modal re-runs the input from the start)
    if os.path.exists(ck):
        C = torch.load(ck, map_location=dev, weights_only=False)
        for d, c in zip(M, C['models']):
            d['m'].load_state_dict(c['m']); d['opt'].load_state_dict(c['opt']); d['sch'].load_state_dict(c['sch']); d['best'] = c['best']
        ep0, step = C['ep'] + 1, C['step']; random.seed(seed + ep0); log('RESUMED at epoch', ep0, 'step', step)
    # r2 fix (OOM): ONE DataLoader for all epochs (workers forked once; re-forking 28 workers per epoch was OOM-killed in
    # gVisor right after epoch 0). The batch lists of all remaining epochs are drawn up front with the same procedure.
    EB = []
    for ep in range(ep0, epochs):
        tr = []
        for _, n, t, _ in specs:
            tr += random.sample(t, n) if n and n < len(t) else list(t)
        random.shuffle(tr)
        if bucket:   # v2: batches of similar text length (less padding), batch order random
            chunks = [sorted(tr[i:i + bs * 64], key=lambda r: len(r['text'])) for i in range(0, len(tr), bs * 64)]
            bl = [c[i:i + bs] for c in chunks for i in range(0, len(c), bs)]
            bl = [b for b in bl if len(b) == bs]; random.shuffle(bl)
        else:
            bl = [tr[j * bs:(j + 1) * bs] for j in range(len(tr) // bs)]
        EB.append(bl)
    ALL = [b for bl in EB for b in bl]

    class DS(torch.utils.data.Dataset):
        def __len__(s): return len(ALL)
        def __getitem__(s, j): return batch(ALL[j], True)
    def _wi(_):   # boost: one thread per loader worker (cv2/torch thread oversubscription slows the loader)
        cv2.setNumThreads(1); torch.set_num_threads(1)
    import gc; gc.collect(); gc.freeze()
    dl = torch.utils.data.DataLoader(DS(), batch_size=None, shuffle=False, num_workers=workers, prefetch_factor=4, persistent_workers=False,
                                     worker_init_fn=_wi)
    it = iter(dl); log('one loader for', len(EB), 'epochs,', len(ALL), 'batches', mem())
    for ep, bl in zip(range(ep0, epochs), EB):
        te = time.time(); s0 = step
        for _k in range(len(bl)):
            x, y, yl = next(it)
            if step - s0 == 300: log(f'epoch {ep} speed {300 * bs / (time.time() - te):.0f} lines/s', mem())
            if (step - s0) % 1000 == 999: log(f'epoch {ep} step {step}', mem())
            x = x.to(dev, non_blocking=True)
            tl = None
            if T is not None and kd > 0:
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=amp and dev == 'cuda'): tl = T(x)
            for d in M:
                with torch.autocast('cuda', dtype=torch.float16, enabled=amp and dev == 'cuda'):
                    lo = d['m'](x)
                lo = lo.float()
                loss = ctc(lo.log_softmax(-1).permute(1, 0, 2), y, torch.full((len(yl),), lo.shape[1], dtype=torch.long), yl)
                if tl is not None:
                    kl = nn.functional.kl_div((lo / temp).log_softmax(-1), (tl.float() / temp).log_softmax(-1), log_target=True, reduction='batchmean') / lo.shape[1]
                    loss = loss + kd * temp * temp * kl
                d['opt'].zero_grad(); d['scaler'].scale(loss).backward(); d['scaler'].unscale_(d['opt'])
                nn.utils.clip_grad_norm_(d['m'].parameters(), 5); d['scaler'].step(d['opt']); d['scaler'].update(); d['sch'].step()
                d['loss'] = loss.item()
            step += 1
            if step >= steps: break
        log(f'epoch {ep} end of loop', mem())
        for d, ev in zip(M, evaluate([d['m'] for d in M])):
            cer = sum(v[0] for v in ev.values()) / len(ev)
            line = f'epoch {ep} step {step} loss {d["loss"]:.4f} mean_val_CER {cer:.3f} {json.dumps(ev)} t {round(time.time() - t0)}s'
            log(d['run'], line); open(f"{d['out']}/train.log", 'a').write(line + '\n')
            if cer <= d['best']:
                d['best'] = cer; torch.save(d['m'].state_dict(), f"{d['out']}/best.pt")
        torch.save(dict(ep=ep, step=step, models=[dict(m=d['m'].state_dict(), opt=d['opt'].state_dict(), sch=d['sch'].state_dict(),
                                                        best=d['best']) for d in M]), ck + '.tmp'); os.replace(ck + '.tmp', ck)
        log(f'epoch {ep} checkpoint saved, rss_main_mb', round(int(open('/proc/self/status').read().split('VmRSS:')[1].split()[0]) / 1024))
        vol.commit()
        if step >= steps: break
    res = []
    for d in M:
        m = d['m']; m.load_state_dict(torch.load(f"{d['out']}/best.pt")); m.eval().cpu()
        torch.onnx.export(m, torch.zeros(1, 1, H, 200), f"{d['out']}/crnn.onnx", input_names=['x'], output_names=['y'],
                          dynamic_axes={'x': {0: 'b', 3: 'w'}, 'y': {0: 'b', 1: 't'}}, opset_version=17, dynamo=False)
        log(d['run'], 'best mean val CER', d['best'], 'exported'); res.append((d['run'], d['best']))
    vol.commit()
    return res


@app.function(image=image, gpu='H100', cpu=32, memory=200000, timeout=12 * 3600, volumes={'/vol': vol})
def train(run: str, **kw):
    return _train(run, **kw)


@app.function(image=image, gpu='A100-80GB', cpu=32, memory=131072, timeout=12 * 3600, volumes={'/vol': vol})
def train_a100(run: str, **kw):
    return _train(run, **kw)


@app.function(image=image, gpu='L40S', cpu=32, memory=131072, timeout=12 * 3600, volumes={'/vol': vol})
def train_l40s(run: str, **kw):
    return _train(run, **kw)


@app.function(image=image, cpu=16, memory=32768, timeout=3600, volumes={'/vol': vol})
def smoke(run: str, **kw):   # CPU smoke test of the same code (tiny data, 1 epoch)
    return _train(run, **kw)



@app.local_entrypoint()
def smoke_main():
    print(smoke.remote('job4_zz_smoke2', data='eng_2027.tar:300,job4_synth1.tar:300', size='half', epochs=1, workers=4))


@app.local_entrypoint()
def run_main(run: str, kw: str = '{}'):
    """modal run job4_crnn.py::run_main --run R --kw '{"data": ..., "size": ...}' (keep the client alive: longjob)"""
    print(train.remote(run, **json.loads(kw)))
