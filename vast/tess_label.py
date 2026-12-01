"""Tesseract's own readings of the training line crops (2026-11-28): the targets for a GPU reader that reads LIKE Tesseract.
Label-trained readers share our labels' blind spots (gold: "दहनीं देवी" read "दहनी देवी" by every learned reader, unflagged);
Tesseract was trained on other data. A reader trained on Tesseract's outputs should err like Tesseract, not like the CRNNs.
Same call as production (eci_ocr Engines.tess_many with the C API): tess_prep (Lanczos x3, pad 24 white), lang hin, psm 7,
oem 1 (LSTM), the crop as stored in the training tar. Lines of gold EPICs are skipped.
  /venv/bin/python tess_label.py --tars A.tar,B.tar --exclude excl.json --out targets.jsonl --procs 46
Output: one JSON line per crop {"tar": basename, "img": basename, "text": Tesseract's raw output}.
"""
import argparse, json, os, sys, tarfile, time
import multiprocessing as mp
sys.path.insert(0, '/app/eciocr/prod')
os.environ.setdefault('OMP_THREAD_LIMIT', '1')

ap = argparse.ArgumentParser()
ap.add_argument('--tars', required=True); ap.add_argument('--exclude', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--procs', type=int, default=8)
a = ap.parse_args()
FIELDS = {'line0', 'line1', 'line2', 'line3'}
XE = set(json.load(open(a.exclude)))
_E = None


def _init():
    global _E
    import eci_ocr as E
    _E = (E, E.TessAPI(E.STD_TESSDATA))


def _read(job):
    tn, img, png = job
    import cv2, numpy as np
    E, api = _E
    im = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
    if im is None or im.size == 0: return None
    h = api.get('hin', 7, None)
    return {'tar': tn, 'img': img, 'text': api.read(h, E.Engines.tess_prep(im))}


def jobs():
    for p in a.tars.split(','):
        tn = os.path.basename(p)
        t = tarfile.open(p); lab = None
        for m in t:
            if m.name.endswith('labels.jsonl'):
                lab = [json.loads(l) for l in t.extractfile(m).read().decode().splitlines() if l.strip()]; break
        want = {os.path.basename(r['img']) for r in lab if r.get('field') in FIELDS and r.get('epic') not in XE}
        t = tarfile.open(p)
        for m in t:
            b = os.path.basename(m.name)
            if b in want and m.isfile():
                yield tn, b, t.extractfile(m).read()


if __name__ == '__main__':
    t0 = time.time(); n = 0
    with mp.Pool(a.procs, _init) as pool, open(a.out, 'w', encoding='utf-8') as out:
        for r in pool.imap_unordered(_read, jobs(), chunksize=64):
            if r is None: continue
            out.write(json.dumps(r, ensure_ascii=False) + '\n'); n += 1
            if n % 50000 == 0: print(f'{n} lines {time.time() - t0:.0f} s', flush=True)
    print(f'done {n} lines {time.time() - t0:.0f} s', flush=True)
