"""Bengali CRNN-CTC line reader: model, charset, text normalisation, image preparation and greedy decode.

Same model family as eciocr/train_englr/j4r3_crnn_box.py (7 conv blocks + BN + ReLU, BiLSTM, CTC; input height 48; ONNX
input 'x' (b, 1, 48, w), output 'y' logits (b, w/4, len(charset) + 1)), so eciocr/prod/eci_ocr.py Engines loads it unchanged.
Charset = models/lang_ben_r5_half_i8/charset.json (the lbR5 charset; index 0 of the output = CTC blank, k -> charset[k - 1]).
Pure parts (no torch import at module level) are tested in tests/test_train_ben.py.
"""
import json, os, random, unicodedata

import cv2
import numpy as np

H = 48
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHARSET = os.path.join(REPO, 'models', 'lang_ben_r5_half_i8', 'charset.json')
# c1, c2, c3, c4 conv widths, LSTM hidden, LSTM layers (j4r3_crnn_box.py WIDTHS)
WIDTHS = {'base': (64, 128, 256, 384, 256, 2), 'big': (96, 192, 384, 512, 384, 3), '3q': (48, 96, 192, 288, 192, 2),
          'half': (32, 64, 128, 192, 128, 2), 'xl': (128, 256, 512, 640, 512, 3),
          'q': (16, 32, 64, 96, 96, 2)}   # q: lbR5's lang_ben_r5_q_i8 (quarter width)


def make_crnn(size, n_out):
    import torch.nn as nn
    c1, c2, c3, c4, hid, nl = WIDTHS[size]

    class CRNN(nn.Module):
        def __init__(s):
            super().__init__()
            def blk(i, o, pool): return [nn.Conv2d(i, o, 3, 1, 1), nn.BatchNorm2d(o), nn.ReLU(True)] + ([nn.MaxPool2d(pool)] if pool else [])
            s.cnn = nn.Sequential(*blk(1, c1, (2, 2)), *blk(c1, c2, (2, 2)), *blk(c2, c3, None), *blk(c3, c3, (2, 1)),
                                  *blk(c3, c4, None), *blk(c4, c4, (2, 1)), *blk(c4, c4, (3, 1)))   # 48/2/2/2/2/3 = 1
            s.rnn = nn.LSTM(c4, hid, num_layers=nl, bidirectional=True, batch_first=True, dropout=0.2 if nl > 1 else 0.0)
            s.fc = nn.Linear(2 * hid, n_out)

        def forward(s, x):
            f = s.cnn(x).squeeze(2).permute(0, 2, 1)
            return s.fc(s.rnn(f)[0])
    return CRNN()


def load_charset(path=CHARSET):
    return json.load(open(path, encoding='utf-8'))


def norm_text(s):
    """NFC, no zero-width joiners (not in the charset), single spaces, stripped."""
    s = unicodedata.normalize('NFC', s or '').replace('‌', '').replace('‍', '')
    return ' '.join(s.split())


def encode(text, cmap):
    """Label ids (1-based, 0 = blank) or None when a character is not in the charset."""
    try:
        return [cmap[c] for c in text]
    except KeyError:
        return None


def filter_labels(rows, cmap, fields=None):
    """Rows with normalised, non-empty, in-charset text (and field in `fields` when given) -> (kept rows, counts)."""
    kept, n = [], {'empty': 0, 'off_charset': 0, 'field': 0}
    for r in rows:
        t = norm_text(r.get('text'))
        if not t:
            n['empty'] += 1
        elif fields and r.get('field') not in fields:
            n['field'] += 1
        elif encode(t, cmap) is None:
            n['off_charset'] += 1
        else:
            kept.append(dict(r, text=t))
    return kept, n


def greedy_decode(seq, charset):
    """CTC greedy decode of one argmax sequence: merge repeats, drop blanks (0); k -> charset[k - 1]."""
    out, prev = [], 0
    for k in seq:
        k = int(k)
        if k != prev and k != 0:
            out.append(charset[k - 1])
        prev = k
    return ''.join(out)


def to_input(im, pad=5):
    """Engine preparation (eci_ocr.py Engines._crnn_batch): pad white, height 48 (cubic, width 8..800), invert, / 255."""
    im = cv2.copyMakeBorder(im, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    w = min(800, max(8, int(im.shape[1] * H / im.shape[0])))
    return (255 - cv2.resize(im, (w, H), interpolation=cv2.INTER_CUBIC)).astype(np.float32) / 255.0


def pad_batch(xs):
    """(n, 1, 48, W) float32, W = max width rounded up to 4, zero (= white) on the right, as the engine pads."""
    W = (max(x.shape[1] for x in xs) + 3) // 4 * 4
    X = np.zeros((len(xs), 1, H, W), np.float32)
    for i, x in enumerate(xs):
        X[i, 0, :, :x.shape[1]] = x
    return X


def decode_batch(logits, widths, charset):
    """Greedy text per crop from (n, T, C) logits, frames trimmed to width // 4 + 1 as the engine does."""
    am = logits.argmax(-1)
    return [greedy_decode(a[: w // 4 + 1], charset) for a, w in zip(am, widths)]


STAMP_WORDS = ['DELETED', 'UNDER ADJUDICATION', 'ADJUDICATION', 'SHIFTED', 'DEAD']


def augment(im, rnd=random, stamp=0.0):
    """Scanned-print augmentations on a grey uint8 crop (white background). Returns a new crop and the pad to use."""
    h, w = im.shape
    if rnd.random() < 0.5:   # small scale (resolution) change
        f = rnd.uniform(0.7, 1.15)
        im = cv2.resize(im, (max(4, round(w * f)), max(4, round(h * f))), interpolation=rnd.choice([cv2.INTER_AREA, cv2.INTER_LINEAR]))
    if rnd.random() < 0.3:   # small shear (italic-like slant of the scan)
        h, w = im.shape; sh = rnd.uniform(-0.15, 0.15)
        M = np.float32([[1, sh, max(0.0, -sh * h)], [0, 1, 0]])
        im = cv2.warpAffine(im, M, (w + int(abs(sh) * h) + 1, h), borderValue=255)
    if rnd.random() < 0.2:
        im = cv2.GaussianBlur(im, (3, 3), rnd.uniform(0.3, 0.9))
    if rnd.random() < 0.15:
        k = np.ones((2, 2), np.uint8); im = cv2.erode(im, k) if rnd.random() < 0.5 else cv2.dilate(im, k)
    if rnd.random() < 0.4:
        ok, buf = cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, rnd.randint(25, 90)])
        im = cv2.imdecode(buf, 0) if ok else im
    im = np.clip(im.astype(np.float32) * rnd.uniform(0.85, 1.15) + rnd.uniform(-20, 20), 0, 255).astype(np.uint8)
    if rnd.random() < 0.3:   # empty tail right of the text (the engine's crops keep box space there)
        im = cv2.copyMakeBorder(im, 0, 0, 0, int(im.shape[1] * rnd.uniform(0.05, 0.6)) + 2, cv2.BORDER_CONSTANT, value=255)
    if stamp and rnd.random() < stamp:   # grey rotated stamp letters crossing the line
        hh, ww = im.shape; sc = hh * rnd.uniform(1.0, 2.2) / 22.0
        cw, ch = ww + 2 * hh, hh * 5
        st = np.full((ch, cw), 255, np.uint8)
        org = (rnd.randint(0, max(1, ww)), ch // 2 + rnd.randint(-hh, hh))
        cv2.putText(st, rnd.choice(STAMP_WORDS), org, cv2.FONT_HERSHEY_SIMPLEX, sc, 0, max(1, int(sc * 2.5)), cv2.LINE_AA)
        st = cv2.warpAffine(st, cv2.getRotationMatrix2D(org, rnd.uniform(-50, 50), 1.0), (cw, ch), borderValue=255)
        st = cv2.GaussianBlur(st, (0, 0), rnd.uniform(0.6, 2.0))
        g = rnd.uniform(60, 170); st = (255 - (255 - st.astype(np.float32)) * (255 - g) / 255).astype(np.uint8)
        im = np.minimum(im, st[2 * hh:3 * hh, hh:hh + ww])
    return im, rnd.randint(2, 8)
