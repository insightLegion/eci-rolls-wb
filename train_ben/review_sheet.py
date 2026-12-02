"""review_sheet.py: an Excel workbook for a Bengali reader to check name crops and spelling pairs by hand.

  python train_ben/review_sheet.py OUT.xlsx --lines DATA_DIR --lex LEX.json [--s03 LEX_S03.json] --models DIR,DIR,... [--n 250]

Sheet "Names": held-out name / relation crops (picture + every reader's text) where the readers do not all agree, the
u-kar-after-ম cases first. The reader types the printed text in "Correct text". Sheet "Spelling pairs": token pairs one
mark apart (ু/ূ, ি/ী, ঁ, ্, reph, nukta) that are both common in the S25 output; the reader marks which forms are real.
Read the answers back with: python train_ben/review_sheet.py --read OUT.xlsx (prints JSON lines).
"""
import argparse, io, json, os, sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'eciocr', 'prod')); sys.path.insert(0, os.path.join(HERE, '..', 'eciocr', 'ocr'))
import crnn as C   # noqa: E402

HELP = [
    'Sheet "Names": each row is one line cut from a West Bengal roll (held-out ACs). The picture is the print.',
    'Type the text after the colon exactly as printed in "Correct text" (only the name part). Keep the print spelling, also when it looks wrong.',
    'If a reading column is already right, you can type its letter (A, B, C, D or T) instead of the text.',
    'Type Y in "Unsure" when the print is not clear. Use "Notes" for anything else.',
    'Sheet "Spelling pairs": two spellings that differ by one mark. Both are common in the OCR output.',
    'In "Real spelling?" type: both / first / second / none. Add a note if the choice depends on the name (Hindu / Muslim / other).',
]


def build(a):
    import onnxruntime as ort
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image as XImage
    from openpyxl.styles import Alignment, Font, PatternFill
    from eci_ocr import Engines
    rows = [json.loads(l) for l in open(os.path.join(a.lines, 'labels.jsonl'), encoding='utf-8') if l.strip()]
    rows = [r for r in rows if r.get('field') in ('name', 'relation')]
    base = os.path.join(a.lines, 'lines')
    ims = [cv2.imread(os.path.join(base, r['img']), cv2.IMREAD_GRAYSCALE) for r in rows]
    mdirs = a.models.split(',')
    reads = []
    for md in mdirs:
        so = ort.SessionOptions(); so.intra_op_num_threads = 4
        s = ort.InferenceSession(os.path.join(md, 'crnn.onnx'), so, providers=['CPUExecutionProvider'])
        CH = json.load(open(os.path.join(md, 'charset.json'), encoding='utf-8'))
        out = []
        for j in range(0, len(ims), 64):
            out += [C.norm_text(o[0]) for o in Engines._crnn_batch(s, s.get_inputs()[0].name, CH, ims[j:j + 64])]
        reads.append(out)
    cand = []
    for i, r in enumerate(rows):
        rs = [m[i] for m in reads] + [C.norm_text(r['reads'].get('tess', ''))]
        if len(set(rs[:len(mdirs)])) == 1 and rs[0] == C.norm_text(r['text']): continue   # every CRNN agrees with the label
        mu = any('মু' in x for x in rs[:len(mdirs)]) and any('মু' not in x and x for x in rs)
        cand.append((0 if mu else 1, i, rs))
    cand.sort()
    cand = cand[:a.n]
    wb = Workbook(); ws = wb.active; ws.title = 'How to fill'
    for k, t in enumerate(HELP, 1): ws.cell(k, 1, t)
    ws.column_dimensions['A'].width = 140
    sh = wb.create_sheet('Names')
    letters = 'ABCD'[:len(mdirs)]
    head = ['#', 'Picture', 'Field'] + [f'{L}: {os.path.basename(os.path.normpath(m))}' for L, m in zip(letters, mdirs)] + \
           ['T: Tesseract', 'Our label', 'Correct text', 'Unsure (Y)', 'Notes', 'line id']
    sh.append(head)
    for c in sh[1]: c.font = Font(bold=True); c.fill = PatternFill('solid', fgColor='DDEBF7')
    widths = [5, 62, 9] + [26] * len(mdirs) + [26, 26, 30, 9, 24, 40]
    for k, w in enumerate(widths): sh.column_dimensions[chr(65 + k)].width = w
    for n, (_, i, rs) in enumerate(cand, 1):
        r = rows[i]
        sh.append([n, '', r['field']] + rs + [r['text'], '', '', '', r['img']])
        im = ims[i]; h = 30; w = int(im.shape[1] * h / im.shape[0])
        ok, png = cv2.imencode('.png', cv2.resize(im, (min(w, 440), h), interpolation=cv2.INTER_AREA))
        xi = XImage(io.BytesIO(png.tobytes())); sh.add_image(xi, f'B{n + 1}')
        sh.row_dimensions[n + 1].height = 26
        for c in sh[n + 1]: c.alignment = Alignment(vertical='center')
        sh.cell(n + 1, len(head) - 3).fill = PatternFill('solid', fgColor='FFF2CC')
    sh.freeze_panes = 'C2'
    # spelling pairs
    import ctcvar_ben
    lex = json.load(open(a.lex, encoding='utf-8')); s03 = json.load(open(a.s03, encoding='utf-8')) if a.s03 else {}
    pairs = {}
    for t, n in lex.items():
        if n < a.min_count: break   # lexicon is sorted by count
        for v in ctcvar_ben.variants(t):
            m = lex.get(v, 0)
            if m >= a.min_count and (v, t) not in pairs: pairs[(t, v)] = (n, m)
    ps = sorted(pairs.items(), key=lambda kv: -min(kv[1]))[:a.pairs]
    sp = wb.create_sheet('Spelling pairs')
    sp.append(['#', 'First spelling', 'Count in S25 OCR', 'Count in Assam digital text', 'Second spelling', 'Count in S25 OCR',
               'Count in Assam digital text', 'Real spelling? (both / first / second / none)', 'Notes'])
    for c in sp[1]: c.font = Font(bold=True); c.fill = PatternFill('solid', fgColor='DDEBF7')
    for k, w in enumerate([5, 22, 14, 14, 22, 14, 14, 30, 40]): sp.column_dimensions[chr(65 + k)].width = w
    for n, ((t, v), (c1, c2)) in enumerate(ps, 1):
        sp.append([n, t, c1, s03.get(t, 0), v, c2, s03.get(v, 0), '', ''])
        sp.cell(n + 1, 8).fill = PatternFill('solid', fgColor='FFF2CC')
    for ws_ in (sh, sp):
        for row in ws_.iter_rows(min_row=2):
            for c in row:
                if isinstance(c.value, str): c.font = Font(name='Nirmala UI', size=12)
    wb.save(a.out)
    print(json.dumps(dict(out=a.out, name_rows=len(cand), mu_rows=sum(1 for c in cand if c[0] == 0), pair_rows=len(ps))))


def read(path):
    from openpyxl import load_workbook
    wb = load_workbook(path)
    for name in ('Names', 'Spelling pairs'):
        ws = wb[name]; head = [c.value for c in ws[1]]
        for row in ws.iter_rows(min_row=2, values_only=True):
            d = dict(zip(head, row))
            if any(d.get(k) for k in ('Correct text', 'Unsure (Y)', 'Real spelling? (both / first / second / none)', 'Notes')):
                print(json.dumps(dict(sheet=name, **{k: v for k, v in d.items() if v not in (None, '')}), ensure_ascii=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('out', nargs='?'); ap.add_argument('--read', default='')
    ap.add_argument('--lines', default=''); ap.add_argument('--lex', default=''); ap.add_argument('--s03', default='')
    ap.add_argument('--models', default=''); ap.add_argument('--n', type=int, default=250)
    ap.add_argument('--pairs', type=int, default=200); ap.add_argument('--min-count', type=int, default=300)
    a = ap.parse_args()
    read(a.read) if a.read else build(a)
