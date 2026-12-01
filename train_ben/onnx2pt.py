"""lbR5-style crnn.onnx (fp32 or int8 QDQ) -> torch state_dict of crnn.make_crnn(size) for --init.

The exporter folded BatchNorm into the convolutions, so the BN layers come back as identity; train_crnn.py re-estimates them
from data (bn_calibrate) before training. int8 weights are dequantised ((q - zp) * scale). Activation Q/DQ pairs are dropped:
the int8 model clips activations there, the float copy does not (see docs/GPU_RESULT.md), so its readings differ a little.
  python train_ben/onnx2pt.py models/lang_ben_r5_half_i8 out.pt   (prints the size it found)
"""
import sys

import numpy as np


def convert(path):
    import onnx, torch
    from onnx import numpy_helper
    from crnn import WIDTHS
    g = onnx.load(path if path.endswith('.onnx') else f'{path}/crnn.onnx').graph
    init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    prod = {o: n for n in g.node for o in n.output}

    def val(name):   # initializer, or DequantizeLinear of initializers
        if name in init:
            return init[name].astype(np.float32)
        n = prod[name]
        if n.op_type == 'DequantizeLinear':
            q, s, z = (init[i] for i in n.input[:3])
            ax = next((a.i for a in n.attribute if a.name == 'axis'), 1)
            shp = [1] * q.ndim
            if s.ndim:
                shp[ax] = -1
            return ((q.astype(np.float32) - z.astype(np.float32).reshape(shp)) * s.reshape(shp)).astype(np.float32)
        if n.op_type in ('Identity', 'Transpose') and n.input[0] in init:   # an exporter's constant op
            v = init[n.input[0]]
            return v.T.copy() if n.op_type == 'Transpose' else v
        raise ValueError(f'{name}: made by {n.op_type}, not a constant')

    convs = [n for n in g.node if n.op_type == 'Conv']
    lstms = [n for n in g.node if n.op_type == 'LSTM']
    widths = tuple(val(c.input[1]).shape[0] for c in convs)
    size = next(k for k, v in WIDTHS.items() if (v[0], v[1], v[2], v[2], v[3], v[3], v[3]) == widths and v[5] == len(lstms))
    hid = WIDTHS[size][4]
    sd = {}
    for k, (c, idx) in enumerate(zip(convs, (0, 4, 8, 11, 15, 18, 22))):   # Conv2d positions in nn.Sequential
        w = val(c.input[1]); b = val(c.input[2]) if len(c.input) > 2 else np.zeros(w.shape[0], np.float32)
        sd[f'cnn.{idx}.weight'], sd[f'cnn.{idx}.bias'] = w, b
        o = w.shape[0]; bn = idx + 1
        sd[f'cnn.{bn}.weight'], sd[f'cnn.{bn}.bias'] = np.ones(o, np.float32), np.zeros(o, np.float32)
        sd[f'cnn.{bn}.running_mean'], sd[f'cnn.{bn}.running_var'] = np.zeros(o, np.float32), np.full(o, 1 - 1e-5, np.float32)
    reorder = lambda a: np.concatenate([a[0:hid], a[2 * hid:3 * hid], a[3 * hid:4 * hid], a[hid:2 * hid]])   # ONNX iofc -> torch ifgo
    for layer, n in enumerate(lstms):
        W, R, B = (val(i) for i in n.input[1:4])
        for d, suf in ((0, ''), (1, '_reverse')):
            sd[f'rnn.weight_ih_l{layer}{suf}'] = reorder(W[d]); sd[f'rnn.weight_hh_l{layer}{suf}'] = reorder(R[d])
            sd[f'rnn.bias_ih_l{layer}{suf}'] = reorder(B[d][:4 * hid]); sd[f'rnn.bias_hh_l{layer}{suf}'] = reorder(B[d][4 * hid:])
    mm = [n for n in g.node if n.op_type in ('MatMul', 'Gemm')][-1]
    fw = val(mm.input[1])
    sd['fc.weight'] = fw.T.copy() if mm.op_type == 'MatMul' else fw
    if mm.op_type == 'Gemm':
        sd['fc.bias'] = val(mm.input[2])
    else:
        add = next(n for n in g.node if n.op_type == 'Add' and mm.output[0] in n.input)
        sd['fc.bias'] = val(next(i for i in add.input if i != mm.output[0]))
    return size, {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in sd.items()}


if __name__ == '__main__':
    import torch
    size, sd = convert(sys.argv[1])
    torch.save(sd, sys.argv[2])
    print(size, len(sd), 'tensors ->', sys.argv[2])
