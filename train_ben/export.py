"""best.pt -> engine model dirs: OUT/crnn (fp32 ONNX) and OUT/crnn_i8 (int8 static QDQ), each with crnn.onnx, charset.json,
arch.json, the layout eci_ocr.py Engines reads (--crnn DIR). Then a parity check: fp32 vs int8 greedy text on N val crops.

  python train_ben/export.py OUT [--val DIR] [--calib 600] [--parity 1000] [--exclude-first 2]
ONNX: input 'x' (b, 1, 48, w) float32 = (255 - resized crop) / 255, output 'y' logits (b, w/4, charset + 1), dynamic b and w,
opset 17 (as j4r3_crnn_box.py). int8 as the lbR5 models: Conv (+ MaxPool) only, per-channel int8 weights, uint8 activations,
the first --exclude-first convs kept in float; LSTM and the output layer stay float. Calibration: real val crops, MinMax.
"""
import argparse, json, os, random, shutil, sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crnn as C   # noqa: E402


def crops(val_dir, n, seed=0):
    rows = [json.loads(l) for l in open(os.path.join(val_dir, 'labels.jsonl'), encoding='utf-8') if l.strip()]
    random.Random(seed).shuffle(rows)
    base = val_dir if rows and os.path.exists(os.path.join(val_dir, rows[0]['img'])) else os.path.join(val_dir, 'lines')
    out = []
    for r in rows:
        im = cv2.imread(os.path.join(base, r['img']), cv2.IMREAD_GRAYSCALE)
        if im is not None and min(im.shape) >= 4:
            out.append((im, C.norm_text(r.get('text'))))
        if len(out) >= n:
            break
    return out


def session(path):
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = min(8, os.cpu_count() or 1); so.inter_op_num_threads = 1
    return ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])


def read(sess, ims, charset, bs=32):
    """Greedy text per crop, the engine's way (pad 5, height 48, width-sorted batches padded to a multiple of 4, trim)."""
    order = sorted(range(len(ims)), key=lambda i: ims[i].shape[1] / ims[i].shape[0]); out = [None] * len(ims)
    for k in range(0, len(order), bs):
        idx = order[k:k + bs]; xs = [C.to_input(ims[i]) for i in idx]
        for i, t in zip(idx, C.decode_batch(sess.run(None, {'x': C.pad_batch(xs)})[0], [x.shape[1] for x in xs], charset)):
            out[i] = t
    return out


def main():
    import torch
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--val', default=''); ap.add_argument('--ckpt', default='best.pt')
    ap.add_argument('--calib', type=int, default=600); ap.add_argument('--parity', type=int, default=1000)
    ap.add_argument('--exclude-first', type=int, default=2)
    a = ap.parse_args()
    arch = json.load(open(os.path.join(a.out, 'arch.json'))); charset = C.load_charset(os.path.join(a.out, 'charset.json'))
    val = a.val or arch['args']['val']
    m = C.make_crnn(arch['size'], len(charset) + 1)
    m.load_state_dict(torch.load(os.path.join(a.out, a.ckpt), map_location='cpu')); m.eval()
    f32, i8 = os.path.join(a.out, 'crnn'), os.path.join(a.out, 'crnn_i8')
    for d in (f32, i8):
        os.makedirs(d, exist_ok=True)
        for f in ('charset.json', 'arch.json'):
            shutil.copy(os.path.join(a.out, f), d)
    torch.onnx.export(m, torch.zeros(1, 1, C.H, 200), os.path.join(f32, 'crnn.onnx'), input_names=['x'], output_names=['y'],
                      dynamic_axes={'x': {0: 'b', 3: 'w'}, 'y': {0: 'b', 1: 't'}}, opset_version=17, dynamo=False)
    cal = crops(val, a.calib, seed=1)

    class Reader(CalibrationDataReader):
        def __init__(s):
            s.it = iter([{'x': C.pad_batch([C.to_input(im)])} for im, _ in cal])

        def get_next(s):
            return next(s.it, None)

    import onnx
    convs = [n.name for n in onnx.load(os.path.join(f32, 'crnn.onnx')).graph.node if n.op_type == 'Conv'][:a.exclude_first]
    quantize_static(os.path.join(f32, 'crnn.onnx'), os.path.join(i8, 'crnn.onnx'), Reader(), quant_format=QuantFormat.QDQ,
                    per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    op_types_to_quantize=['Conv', 'MaxPool'], nodes_to_exclude=convs)
    par = crops(val, a.parity, seed=2)
    ims, gold = [p[0] for p in par], [p[1] for p in par]
    t32, t8 = read(session(os.path.join(f32, 'crnn.onnx')), ims, charset), read(session(os.path.join(i8, 'crnn.onnx')), ims, charset)
    with torch.no_grad():   # the ONNX file reads as the torch model does
        x = C.to_input(ims[0]); tt = C.decode_batch(m(torch.from_numpy(C.pad_batch([x]))).numpy(), [x.shape[1]], charset)[0]
    assert tt == t32[0], (tt, t32[0])
    n = max(1, len(ims))
    res = dict(crops=len(ims), calib=len(cal), int8_eq_fp32=round(100 * sum(p == q for p, q in zip(t32, t8)) / n, 2),
               fp32_acc=round(100 * sum(p == g for p, g in zip(t32, gold)) / n, 2), int8_acc=round(100 * sum(p == g for p, g in zip(t8, gold)) / n, 2),
               kb_fp32=os.path.getsize(os.path.join(f32, 'crnn.onnx')) // 1024, kb_int8=os.path.getsize(os.path.join(i8, 'crnn.onnx')) // 1024)
    json.dump(res, open(os.path.join(a.out, 'export.json'), 'w'))
    print(json.dumps(res))


if __name__ == '__main__':
    main()
