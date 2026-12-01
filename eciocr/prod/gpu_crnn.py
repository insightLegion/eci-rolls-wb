"""GPU reader for the CRNN models of eci_ocr (2026-11-28, Vast GPU boxes; the GitHub runners are gone).

One server process per GPU holds every CRNN that the box's OCR processes use. The OCR processes (CPU: PDF pages, boxes, lines,
Tesseract, rules) send their crop batches to it over a Unix socket instead of running the CPU session themselves.

  python gpu_crnn.py serve --sock /run/eci/gpu0.sock [--device 0] [--streams 4] [--tf32 0]
  ECI_CRNN_GPU=/run/eci/gpu0.sock[,/run/eci/gpu1.sock]  (eci_ocr: Engines use RemoteCRNN; each process picks one socket by pid)
  python gpu_crnn.py check --sock S --crnn DIR          (one random batch on the GPU and on the CPU, prints the differences)

What is the same as the CPU path: the model file (the same int8 QDQ ONNX, sha256 as in model_sets.json), the crops, their
order, the batches (the caller forms them exactly as on the CPU: same crops per batch, same padding width), the input values
(uint8 255-x is sent; the graph's Cast + Div by 255 gives the same float32 as numpy's astype(float32) / 255.0) and the greedy CTC
decode (argmax of the softmax, first index on ties as numpy; confidence = the softmax value at the argmax).
What differs: the arithmetic of the kernels. On the GPU the QDQ graph runs as dequantize -> float conv/LSTM -> quantize, on the
CPU as int8 dot products. The readings can differ in rare crops; the gold sets must be run again before a release (RESULT in
models2/gpu/). Only [N, T] argmax (int32) and confidence (float32) come back: 0.6 KB per crop instead of the 46 KB logits.
"""
import argparse
import os
import pickle
import queue
import socket
import socketserver
import struct
import sys
import threading
import time

import numpy as np

_HDR = struct.Struct('<Q')
PIX = int(os.environ.get('ECI_GPU_PIX', '16384'))   # crop columns (N x W) per GPU run
DUMP = os.environ.get('ECI_GPU_DUMP', '')
MODE = '?'
FOLD = os.environ.get('ECI_GPU_FOLD', '1') == '1'   # f32/f16: weight DequantizeLinear folded into float initializers


def _send(sock, obj):
    b = pickle.dumps(obj, protocol=5)
    sock.sendall(_HDR.pack(len(b)) + b)


def _recvn(sock, n):
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if not k:
            raise ConnectionError('GPU server closed the connection')
        got += k
    return buf


def _recv(sock):
    (n,) = _HDR.unpack(_recvn(sock, _HDR.size))
    return pickle.loads(_recvn(sock, n))


# ---------------------------------------------------------------- server

def strip_qdq(m):
    """int8 QDQ graph -> float activations with the same int8 weights: every activation QuantizeLinear -> DequantizeLinear pair
    becomes a Clip to the same range (the saturation stays, the rounding to the int8 grid goes; removing the pair outright gave
    garbage: the models rely on the clip); the weight DequantizeLinear nodes on int8 initializers stay (ORT folds them into
    float weights when the session is made)."""
    from onnx import helper, numpy_helper
    g = m.graph
    init = {t.name: t for t in g.initializer}
    def arr(name):
        return numpy_helper.to_array(init[name]) if name in init else None
    nodes = list(g.node)            # node index = identity (protobuf wrappers are not stable objects)
    drop, rename, new_init, clips = set(), {}, [], []
    cons = {}
    for i, nd in enumerate(nodes):
        for x in nd.input:
            cons.setdefault(x, []).append(i)
    for i, nd in enumerate(nodes):
        if FOLD and nd.op_type == 'DequantizeLinear' and nd.input[0] in init:
            # weight / bias: float initializer (q - zero point) * scale, so that TensorRT gets a plain float graph
            q = arr(nd.input[0]).astype(np.float64); sc = arr(nd.input[1]).astype(np.float64)
            zp = arr(nd.input[2]).astype(np.float64) if len(nd.input) > 2 and nd.input[2] in init else np.zeros_like(sc)
            ax = next((at.i for at in nd.attribute if at.name == 'axis'), 1)
            if sc.size > 1:
                ax = ax % q.ndim; shp = [1] * q.ndim; shp[ax] = sc.size; sc = sc.reshape(shp); zp = zp.reshape(shp)
            new_init.append(numpy_helper.from_array(((q - zp) * sc).astype(np.float32), nd.output[0]))
            drop.add(i)
        elif nd.op_type == 'QuantizeLinear' and nd.input[0] not in init:
            users = cons.get(nd.output[0], [])
            if users and all(nodes[u].op_type == 'DequantizeLinear' for u in users):
                # the pair also saturates to the int8/uint8 range (a uint8 zero point clips at 0 like a ReLU): keep that as Clip
                sc = float(arr(nd.input[1]).reshape(-1)[0])
                zt = init[nd.input[2]] if len(nd.input) > 2 and nd.input[2] in init else None
                zp = float(arr(nd.input[2]).reshape(-1)[0]) if zt is not None else 0.0
                lo, hi = (0, 255) if (zt is not None and zt.data_type == 2) else (-128, 127)     # 2 = UINT8
                k = len(new_init)
                new_init += [numpy_helper.from_array(np.array((lo - zp) * sc, np.float32), f'eci_clip_lo{k}'),
                             numpy_helper.from_array(np.array((hi - zp) * sc, np.float32), f'eci_clip_hi{k}')]
                clips.append(helper.make_node('Clip', [nd.input[0], f'eci_clip_lo{k}', f'eci_clip_hi{k}'], [nd.output[0] + '_eci_clip']))
                drop.add(i)
                for u in users:
                    drop.add(u); rename[nodes[u].output[0]] = nd.output[0] + '_eci_clip'
    def root(x):
        while x in rename:
            x = rename[x]
        return x
    keep = [nd for i, nd in enumerate(nodes) if i not in drop] + clips
    for nd in keep:
        for k, x in enumerate(nd.input):
            nd.input[k] = root(x)
    for o in g.output:
        if o.name in rename:
            keep.append(helper.make_node('Identity', [root(o.name)], [o.name]))
    used = {x for nd in keep for x in nd.input}
    left = [t for t in list(g.initializer) + new_init if t.name in used]
    del g.node[:]
    g.node.extend(keep)
    del g.initializer[:]
    g.initializer.extend(left)
    left_q = sum(1 for nd in g.node if nd.op_type == 'QuantizeLinear' or (nd.op_type == 'DequantizeLinear' and (FOLD or nd.input[0] not in init)))
    if left_q:
        raise RuntimeError(f'strip_qdq: {left_q} activation Q/DQ nodes left')
    return m


def gpu_graph(path, precision='qdq'):
    """The model file + input uint8 'x8' -> Cast -> Div 255 -> the model's input; output y -> Softmax -> ArgMax ('am', int32)
    and ReduceMax ('mp'). precision: 'qdq' = the file as it is; 'f32' = strip_qdq; 'f16' = strip_qdq, then float16 inside
    (input, output and the softmax stay float32). Returns (serialized model, input height)."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    m = onnx.load(path)
    if precision in ('f32', 'f16'):
        m = strip_qdq(m)
    if precision == 'f16':
        from onnxruntime.transformers.float16 import convert_float_to_float16
        m = convert_float_to_float16(m, keep_io_types=True, op_block_list=['DequantizeLinear', 'QuantizeLinear'])
    g = m.graph
    inp = g.input[0]
    dims = [d.dim_param or d.dim_value for d in inp.type.tensor_type.shape.dim]
    H = dims[2]
    g.input.remove(inp)
    g.input.insert(0, helper.make_tensor_value_info('x8', TensorProto.UINT8, dims))
    g.initializer.append(numpy_helper.from_array(np.array(255.0, np.float32), 'eci_k255'))
    pre = [helper.make_node('Cast', ['x8'], ['eci_x8f'], to=TensorProto.FLOAT),
           helper.make_node('Div', ['eci_x8f', 'eci_k255'], [inp.name])]
    for i, n in enumerate(pre):
        g.node.insert(i, n)
    y = g.output[0].name
    g.node.extend([helper.make_node('Softmax', [y], ['eci_p'], axis=-1),
                   helper.make_node('ArgMax', ['eci_p'], ['eci_am64'], axis=-1, keepdims=0, select_last_index=0),
                   helper.make_node('Cast', ['eci_am64'], ['am'], to=TensorProto.INT32),
                   helper.make_node('ReduceMax', ['eci_p'], ['mp'], axes=[-1], keepdims=0)])
    while len(g.output):
        g.output.pop()
    g.output.extend([helper.make_tensor_value_info('am', TensorProto.INT32, ['b', 't']),
                     helper.make_tensor_value_info('mp', TensorProto.FLOAT, ['b', 't'])])
    _toposort(g)
    onnx.checker.check_model(m)
    return m.SerializeToString(), int(H)


def _toposort(g):
    """Order the nodes so that each comes after the producers of its inputs (the float16 converter appends its input casts)."""
    have = {i.name for i in g.input} | {t.name for t in g.initializer} | {''}
    todo, out = list(g.node), []
    while todo:
        rest = []
        for nd in todo:
            if all(x in have for x in nd.input):
                out.append(nd); have.update(nd.output)
            else:
                rest.append(nd)
        if len(rest) == len(todo):
            raise RuntimeError('graph has a cycle or a missing input: ' + ', '.join(x for nd in rest for x in nd.input if x not in have)[:200])
        todo = rest
    del g.node[:]
    g.node.extend(out)


class Models:
    def __init__(self, device, streams, tf32, algo, provider='cuda', session_mem=0, precision='qdq', trt=0, trt_cache='/root/trt_cache'):
        self.device, self.streams, self.tf32, self.algo, self.provider = device, streams, tf32, algo, provider
        self.precision, self.trt, self.trt_cache = precision, trt, trt_cache
        self.session_mem = session_mem     # bytes per session arena (0 = no cap)
        self.lock = threading.Lock()
        self.by_path = {}       # abs path -> id
        self.pools = []         # id -> Queue of sessions
        self.heights = []
        self.stats = {'runs': 0, 'crops': 0, 'busy_s': 0.0}
        self.slock = threading.Lock()

    def load(self, path):
        import onnxruntime as ort
        path = os.path.abspath(path)
        with self.lock:
            if path in self.by_path:
                i = self.by_path[path]
                return i, self.heights[i]
            blob, H = gpu_graph(os.path.join(path, 'crnn.onnx'), self.precision)
            q = queue.Queue()
            for _ in range(self.streams):
                so = ort.SessionOptions()
                so.log_severity_level = 3
                # the few CPU nodes (Shape, Gather...) need no thread pool; a spinning pool burnt 10-18 cores per process that
                # the box's Tesseract needs (measured with top on the RTX 4090 box)
                so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
                so.add_session_config_entry('session.intra_op.allow_spinning', '0')
                so.add_session_config_entry('session.inter_op.allow_spinning', '0')
                if self.provider == 'cpu':     # plumbing test: the same graph on CPU must give the CPU path's readings exactly
                    so.intra_op_num_threads = 1
                    s = ort.InferenceSession(blob, so, providers=['CPUExecutionProvider'])
                    q.put(s)
                    continue
                prov = [('CUDAExecutionProvider', {'device_id': self.device, 'cudnn_conv_algo_search': self.algo,
                                                   'use_tf32': int(self.tf32), 'arena_extend_strategy': 'kSameAsRequested',
                                                   'do_copy_in_default_stream': int(os.environ.get('ECI_GPU_DEFSTREAM', '0')),
                                                   **({'gpu_mem_limit': self.session_mem} if self.session_mem else {})}),
                        'CPUExecutionProvider']
                want = 'CUDAExecutionProvider'
                notrt = any(x and x in path for x in os.environ.get('ECI_GPU_NOTRT', '').split(','))
                if self.trt and not notrt:      # TensorRT fp16 engine for the whole float graph (built once, cached on disk per model)
                    t = trt_provider(True, self.trt_cache, os.path.basename(path) + '_' + self.precision, H, max_w=max_width(path))
                    t[1]['device_id'] = self.device
                    t[1]['trt_max_workspace_size'] = 1 << 30
                    prov = [t] + prov
                    want = 'TensorrtExecutionProvider'
                s = ort.InferenceSession(blob, so, providers=prov)
                if s.get_providers()[0] != want:
                    raise RuntimeError(f'{want} not active for {path}: {s.get_providers()}')
                q.put(s)
            i = len(self.pools)
            self.pools.append(q)
            self.heights.append(H)
            self.by_path[path] = i
            print(f'loaded {path} as {i} (H {H}, {self.streams} sessions)', flush=True)
            return i, H

    def run(self, i, xs):
        if DUMP:      # test aid: keep the real batches the clients send (ECI_GPU_DUMP=DIR)
            with self.slock:
                self.stats['dumped'] = k = self.stats.get('dumped', 0) + 1
            if k <= 400:
                np.savez_compressed(os.path.join(DUMP, f'{k:04d}_m{i}.npz'), *xs)
        q = self.pools[i]
        s = q.get()
        t = time.time()
        try:
            out = []
            for x in xs:
                # split along N only (same padded width W, so every crop gets the same input as in the caller's batch; crops of a
                # batch do not interact): at most PIX columns per run keeps one run inside the session's memory cap
                step = max(1, PIX // max(1, x.shape[3]))
                if len(x) <= step:
                    out.append(tuple(s.run(['am', 'mp'], {'x8': x})))
                else:
                    parts = [s.run(['am', 'mp'], {'x8': x[j:j + step]}) for j in range(0, len(x), step)]
                    out.append((np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])))
        finally:
            q.put(s)
        dt = time.time() - t
        with self.slock:
            self.stats['runs'] += len(xs)
            self.stats['crops'] += sum(len(x) for x in xs)
            self.stats['busy_s'] += dt
        return out


def serve(a):
    if a.preload_dlls:
        import onnxruntime as ort
        try:
            ort.preload_dlls()      # CUDA / cuDNN from the nvidia-* pip wheels
        except Exception as e:      # noqa: BLE001  (an image with system CUDA needs none)
            print('preload_dlls:', e, flush=True)
    mem = 0
    if a.provider == 'cuda':
        # every session has its own arena that only grows (one batch of 64 crops 800 px wide needs ~1 GB): cap each so that
        # max_models x streams sessions fit in --mem-frac of the card (28 uncapped sessions ran a 24 GB RTX 4090 out of memory)
        import subprocess
        tot = int(subprocess.run(['nvidia-smi', '-i', str(a.device), '--query-gpu=memory.total', '--format=csv,noheader,nounits'],
                                 capture_output=True, text=True).stdout.split()[0]) * 2**20
        mem = int(tot * a.mem_frac / (a.max_models * a.streams * a.procs))
        print(f'GPU memory {tot >> 20} MiB: {mem >> 20} MiB per session ({a.max_models} models x {a.streams} sessions)', flush=True)
    if a.trt and a.precision == 'qdq':
        sys.exit('--trt needs --precision f32 (TensorRT takes no uint8 zero points; its fp16 engine is built from the float graph)')
    global MODE
    MODE = ('tensorrt-fp16' if a.trt else f'cuda-{a.precision}' + ('-tf32' if a.tf32 else '')) + \
           ('' if a.precision == 'qdq' else '/clip-graph')
    M = Models(a.device, a.streams, a.tf32, a.algo, a.provider, mem, a.precision, a.trt)

    class H(socketserver.BaseRequestHandler):
        def handle(self):
            c = self.request
            while True:
                try:
                    msg = _recv(c)
                except ConnectionError:
                    return
                try:
                    if msg[0] == 'load':
                        _send(c, ('ok', M.load(msg[1])))
                    elif msg[0] == 'run':
                        _send(c, ('ok', M.run(msg[1], msg[2])))
                    elif msg[0] == 'mode':
                        _send(c, ('ok', MODE))
                    elif msg[0] == 'stats':
                        _send(c, ('ok', dict(M.stats)))
                    else:
                        _send(c, ('err', f'unknown op {msg[0]!r}'))
                except Exception as e:  # noqa: BLE001  (the client raises it: the item fails, no silent CPU fallback)
                    _send(c, ('err', f'{type(e).__name__}: {e}'))

    class S(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = True
        request_queue_size = 1024

    if os.path.exists(a.sock):
        os.remove(a.sock)
    os.makedirs(os.path.dirname(os.path.abspath(a.sock)), exist_ok=True)
    srv = S(a.sock, H)
    os.chmod(a.sock, 0o600)
    print(f'gpu_crnn serving on {a.sock} (device {a.device}, {a.streams} sessions per model, tf32 {a.tf32}, algo {a.algo}, '
          f'precision {a.precision}, tensorrt fp16 {a.trt})', flush=True)

    def report():
        last = dict(M.stats)
        while True:
            time.sleep(60)
            s = dict(M.stats)
            print(f"stats: {s['crops'] - last['crops']} crops/min, {s['runs'] - last['runs']} runs/min, "
                  f"busy {s['busy_s'] - last['busy_s']:.1f} session-s/min", flush=True)
            last = s
    threading.Thread(target=report, daemon=True).start()
    srv.serve_forever()


# ---------------------------------------------------------------- client

_CONN = {}      # (pid, sock path) -> socket


def _conn(path):
    k = (os.getpid(), path)
    c = _CONN.get(k)
    if c is None:
        c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        for i in range(60):          # the server may still be loading at box start
            try:
                c.connect(path)
                break
            except (FileNotFoundError, ConnectionRefusedError):
                if i == 59:
                    raise
                time.sleep(1)
        _CONN[k] = c
    return c


def _call(path, msg):
    c = _conn(path)
    _send(c, msg)
    st, val = _recv(c)
    if st != 'ok':
        raise RuntimeError(f'GPU server: {val}')
    return val


class _Inp:
    def __init__(self, H):
        self.name, self.shape = 'x8', ['b', 1, H, 'w']


class RemoteCRNN:
    """Stands in for an onnxruntime session in eci_ocr.Engines (get_inputs()[0].name / .shape[2]); run_u8 takes a list of uint8
    batches [N, 1, H, W] and returns [(argmax [N, T] int32, confidence [N, T] float32)]."""
    remote = True

    def __init__(self, socks, model_dir):
        self.socks = socks
        self.dir = os.path.abspath(model_dir)
        self._id = {}       # pid -> model id on its server
        self.H = None
        self._load()

    def _sock(self):
        return self.socks[os.getpid() % len(self.socks)]

    def _load(self):
        pid = os.getpid()
        if pid not in self._id:
            i, H = _call(self._sock(), ('load', self.dir))
            self._id[pid] = i
            self.H = H
        return self._id[pid]

    def get_inputs(self):
        return [_Inp(self.H)]

    def run_u8(self, xs):
        return _call(self._sock(), ('run', self._load(), xs))


def socks_from_env():
    v = os.environ.get('ECI_CRNN_GPU', '').strip()
    return [s for s in v.split(',') if s] if v else []


def device_name():
    """'cuda:<GPU name>:<server mode>' for the summaries and ocr_tools (which hardware and which graph read the crops; mode e.g.
    'tensorrt-fp16/clip-graph' or 'cuda-qdq')."""
    try:
        import subprocess
        r = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], capture_output=True, text=True, timeout=10)
        names = sorted({l.strip() for l in r.stdout.splitlines() if l.strip()})
        gpu = '+'.join(names) if names else '?'
    except Exception:  # noqa: BLE001
        gpu = '?'
    try:
        modes = sorted({_call(s, ('mode',)) for s in socks_from_env()})
    except Exception:  # noqa: BLE001
        modes = ['?']
    return f"cuda:{gpu}:{'+'.join(modes)}"


# ---------------------------------------------------------------- check

def check(a):
    import onnxruntime as ort
    rng = np.random.default_rng(1)
    r = RemoteCRNN([a.sock], a.crnn)
    H = r.H
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    cpu = ort.InferenceSession(os.path.join(a.crnn, 'crnn.onnx'), so, providers=['CPUExecutionProvider'])
    inp = cpu.get_inputs()[0].name
    X8 = (rng.random((64, 1, H, 320)) * 60).astype(np.uint8)
    X8[:, :, 10:38, 20:300] = rng.integers(150, 256, (64, 1, 28, 280), dtype=np.uint8)
    Y = cpu.run(None, {inp: X8.astype(np.float32) / 255.0})[0]
    P = np.exp(Y - Y.max(-1, keepdims=True)); P /= P.sum(-1, keepdims=True)
    t = time.time()
    (am, mp), = r.run_u8([X8])
    print(f'GPU batch 64x{H}x320: {1000 * (time.time() - t):.1f} ms (first call)')
    print('argmax equal:', float((am == P.argmax(-1)).mean()), 'max |conf diff|:', float(np.abs(mp - P.max(-1)).max()))
    t = time.time()
    for _ in range(20):
        r.run_u8([X8])
    print(f'GPU 20 batches: {(time.time() - t) / 20 * 1000:.1f} ms per batch of 64')


def max_width(model_dir):
    """Widest padded input the client sends this model (eci_ocr._crnn_remote): cap int(800 * xs) (arch.json 'xs', job3 stretch
    models 1.5 -> 1200), + NOTRIM_PAD for a 'notrim' model, rounded up to 4, + 8 spare = 808 for every xs 1.0 model (unchanged)."""
    import json
    try:
        xs = float(json.load(open(os.path.join(model_dir, 'arch.json'))).get('xs', 1.0))
    except (OSError, ValueError):
        xs = 1.0
    pad = int(os.environ.get('ECI_NOTRIM_PAD') or 32) if os.path.exists(os.path.join(model_dir, 'notrim')) else 0
    return (int(800 * xs) + pad + 3) // 4 * 4 + 8


def trt_provider(fp16, cache, name, H, max_n=64, max_w=808):
    """TensorRT for the whole graph: one dynamic profile (N 1-max_n, W 8-max_w), engines cached on disk per model and precision."""
    os.makedirs(cache, exist_ok=True)
    return ('TensorrtExecutionProvider', {
        'device_id': 0, 'trt_fp16_enable': bool(fp16), 'trt_engine_cache_enable': True,
        'trt_engine_cache_path': cache, 'trt_engine_cache_prefix': name, 'trt_timing_cache_enable': True,
        'trt_builder_optimization_level': int(os.environ.get('ECI_TRT_OPT', '3')), 'trt_max_workspace_size': 2 << 30,
        'trt_profile_min_shapes': f'x8:1x1x{H}x8', 'trt_profile_opt_shapes': f'x8:48x1x{H}x320',
        'trt_profile_max_shapes': f'x8:{max_n}x1x{H}x{max_w}'})


def bench(a):
    """Throughput of one model on this GPU: T threads, each on its own session, batches of N crops of width W, for SECS s."""
    import onnxruntime as ort
    try:
        ort.preload_dlls()
    except Exception:  # noqa: BLE001
        pass
    rng = np.random.default_rng(2)
    for prec in a.precisions.split(','):
        for tf32 in [int(x) for x in a.tf32s.split(',')]:
            blob, H = gpu_graph(os.path.join(a.crnn, 'crnn.onnx'), prec)
            cuda = ('CUDAExecutionProvider', {'device_id': 0, 'cudnn_conv_algo_search': a.algo, 'use_tf32': tf32,
                                              'do_copy_in_default_stream': a.defstream, 'arena_extend_strategy': a.arena})
            prov = [trt_provider(a.trt_fp16, a.trt_cache, os.path.basename(os.path.normpath(a.crnn)) + '_' + prec, H), cuda] if a.trt else [cuda]
            t0 = time.time()
            sess = [ort.InferenceSession(blob, providers=prov) for _ in range(a.threads)]
            print(f'  sessions ready in {time.time() - t0:.1f} s ({sess[0].get_providers()[0]})', flush=True)
            X = rng.integers(0, 256, (a.n, 1, H, a.w), dtype=np.uint8)
            for s in sess:
                s.run(['am', 'mp'], {'x8': X})
            cnt = [0] * a.threads
            end = time.time() + a.secs
            def loop(i):
                r = np.random.default_rng(i)
                while time.time() < end:
                    if a.vary:     # shapes as in production: N 20-64, W 60-700 in steps of 4 (bucket: W rounded up to a.vary)
                        n_, w_ = int(r.integers(20, 65)), int(r.integers(15, 176)) * 4
                        w_ = -(-w_ // a.vary) * a.vary
                        x = X[:n_, :, :, :w_] if w_ <= X.shape[3] else np.zeros((n_, 1, H, w_), np.uint8)
                        sess[i].run(['am', 'mp'], {'x8': x}); cnt[i] += n_ / a.n
                    else:
                        sess[i].run(['am', 'mp'], {'x8': X}); cnt[i] += 1
            ts = [threading.Thread(target=loop, args=(i,)) for i in range(a.threads)]
            [t.start() for t in ts]; [t.join() for t in ts]
            print(f'{prec} trt={a.trt}/{a.trt_fp16} tf32={tf32} algo={a.algo} arena={a.arena} vary={a.vary} threads={a.threads} N={a.n} W={a.w}: {sum(cnt) * a.n / a.secs:9.0f} crops/s', flush=True)


def warm(a):
    """Load the models on every socket, one socket after the other: the first builds the TensorRT engines (cached on disk),
    the others load them from the cache (16 servers building the same engines at once took 4x longer)."""
    for sock in a.socks.split(','):
        t = time.time()
        for d in a.crnn:
            _call(sock, ('load', d))
        print(f'{sock}: {len(a.crnn)} models in {time.time() - t:.1f} s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    s = sp.add_parser('serve')
    s.add_argument('--sock', required=True)
    s.add_argument('--device', type=int, default=0)
    s.add_argument('--streams', type=int, default=2)
    s.add_argument('--max-models', type=int, default=8)
    s.add_argument('--mem-frac', type=float, default=0.85)
    s.add_argument('--tf32', type=int, default=0)
    s.add_argument('--algo', default='HEURISTIC', choices=['HEURISTIC', 'DEFAULT', 'EXHAUSTIVE'])
    s.add_argument('--preload-dlls', type=int, default=1)
    s.add_argument('--provider', default='cuda', choices=['cuda', 'cpu'])
    s.add_argument('--precision', default='qdq', choices=['qdq', 'f32', 'f16'])
    s.add_argument('--trt', type=int, default=0)
    s.add_argument('--procs', type=int, default=1, help='server processes on this GPU (memory cap shared)')
    c = sp.add_parser('check')
    c.add_argument('--sock', required=True)
    c.add_argument('--crnn', required=True)
    b = sp.add_parser('bench')
    b.add_argument('--crnn', required=True); b.add_argument('--precisions', default='qdq,f32,f16'); b.add_argument('--tf32s', default='0,1')
    b.add_argument('--threads', type=int, default=4); b.add_argument('--n', type=int, default=48); b.add_argument('--w', type=int, default=320)
    b.add_argument('--secs', type=float, default=6); b.add_argument('--algo', default='HEURISTIC')
    b.add_argument('--defstream', type=int, default=0); b.add_argument('--vary', type=int, default=0)
    b.add_argument('--arena', default='kSameAsRequested')
    b.add_argument('--trt', type=int, default=0); b.add_argument('--trt-fp16', type=int, default=1)
    b.add_argument('--trt-cache', default='/root/trt_cache')
    w = sp.add_parser('warm')
    w.add_argument('--socks', required=True); w.add_argument('--crnn', action='append', required=True)
    a = ap.parse_args()
    if a.cmd == 'warm':
        warm(a)
    elif a.cmd == 'serve':
        serve(a)
    elif a.cmd == 'bench':
        bench(a)
    else:
        check(a)


if __name__ == '__main__':
    sys.exit(main())
