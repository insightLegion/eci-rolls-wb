"""boxsheet.py CASES.jsonl OUT.png [--top F] : one row per case = the box crop (production page image, bbox) + a label line.
CASES lines need src (PDF file name under /root/pdf or full path in 'pdf'), page (1-based), bbox [x,y,w,h], label/code."""
import json, sys, os, glob, cv2, numpy as np
sys.path[:0] = ['/root/kit/repo/eciocr/prod', '/root/kit/repo/eciocr/ocr']
import eci_ocr as E
cs = [json.loads(l) for l in open(sys.argv[1])]
top = float(sys.argv[sys.argv.index('--top') + 1]) if '--top' in sys.argv else 1.0
rows = []
for c in cs:
    p = c.get('pdfpath') or next(iter(glob.glob('/root/pdf/*' + c['src'].split('__')[-1])), None) or glob.glob('/root/kit/*/' + c['src'])[0]
    g = E.page_gray(p, c['page'] - 1)
    x, y, w, h = c['bbox']; im = g[max(0, y - 4): y + int(h * top) + 4, max(0, x - 4): x + w + 4]
    im = cv2.resize(im, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    lab = c.get('label') or f"code {c.get('code')!r} {c.get('lr')}"
    cv = np.full((im.shape[0] + 40, 1100), 255, np.uint8); cv[:im.shape[0], :min(1100, im.shape[1])] = im[:, :1100]
    for k, t in enumerate([lab[i:i + 150] for i in range(0, len(lab), 150)][:2]):
        cv2.putText(cv, t, (2, im.shape[0] + 15 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45, 0, 1)
    rows.append(cv)
cv2.imwrite(sys.argv[2], np.vstack(rows))
