"""s03_render.py: exact-label Bengali line crops from DIGITAL Assam (S03) rolls (SSR 2027 draft, ACs 114-126), src 'digital27'.

  python -I train_ben/s03_render.py --out ~/data/ben-s03r --train 40 --heldout 6 [--ocr-workers 3]

Why: the S25 labels (make_lines.py) come from engine agreement, so they repeat the engines' errors. The S03 2027 drafts are born
digital (font SolaimanLipi, same ECI box layout), and their text layer is already extracted per voter
(eci-rolls-ssr-text/hints/S03-2027-DR/<ac>.jsonl.gz). Same document = exact labels.
How: the engine reads only the largest embedded image of a page (eci_ocr.page_gray), so each page is rendered in grey at the pixel
size of real S25 scans (1239 x 1754, 150 dpi A4) and stored as JPEG at the scans' quantisation (IJG quality 20) in a new PDF.
That PDF goes through the production route (make_lines.run_engine: run_eci, model set lbR5, hook ECI_LINE_DUMP). A box is
matched to the text record of the same EPIC in the same part (rec EPIC or any engine's EPIC read, one match only). The line roles
come from the engine's box_roles (a role found once; boxes with code Q or a stamp give EPIC and serial only).
Label = the printed line rebuilt from the record (print_lines). parts/*.jsonl keep every labelled crop with its distance to the
nearest engine read; pack writes to labels.jsonl only the crops that keep() accepts: this drops mis-cut crops, not misreads.
Held-out: AC 117. Output: OUT/<split>/labels.jsonl + lines/*.png (same rows as ~/data/ben-train), parts/<ac>_<part>.stats.json,
OUT/stats.json. Bucket keys come from the environment (~/.config/s1d/eci-rolls.env); they are never printed."""
import argparse, collections, gzip, json, os, random, shutil, sys, time, unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_lines as M   # noqa: E402
from rapidfuzz.distance import Levenshtein   # noqa: E402

ACS, HELD = range(114, 127), 117
PDF = 'eci-rolls-all-cdn/pdf/S03-2027-DR/{ac}/2027-EROLLGEN-S03-{ac}-SSR-DraftRoll-Revision1-BEN-{part}-WI.pdf'
HINT = 'eci-rolls-ssr-text/hints/S03-2027-DR/{ac}.jsonl.gz'
SCAN_W, JPEG_Q = 1239, 20   # page_gray of S25 scans: 1239 x 1754 px; their JPEG luma table = IJG quality 20


def print_lines(h):
    """Text record -> {crop key role: the line as the 2027 text layer prints it} (NFC, no ZWJ / ZWNJ)."""
    t = {'name': 'নাম : ' + h['name'], 'rel': f"{h['relation_label']}: {h['relation_name']}", 'house': 'বাড়ী নং : ' + h['house_no'],
         'age': f"বয়স : {h['age']} লিঙ্গ : {h['gender']}", 'epic': h['epic'], 'serial': h['serial_no']}
    return {k: unicodedata.normalize('NFC', v).replace('\u200c', '').replace('\u200d', '') for k, v in t.items()}   # as crnn.norm_text


def dist(label, reads):
    """Smallest Levenshtein distance of the label to any engine read (CRNN or Tesseract)."""
    return min((Levenshtein.distance(label, M.norm(r)) for r in reads), default=99)


def keep(d, label, field):
    """A crop is kept when some engine read is within max(1, len/8) of its label; house and age need an exact read. S03 lines
    are set tight: the engine often cuts a line in two (5 or 6 'lines' per box), so a crop loses the top of its digits or carries
    half of the next line. Seen by eye on AC 114 parts 167 + 1 house / age crops at distance 1-3 mostly had unreadable clipped
    digits; name / relation crops at 3-4 are mostly whole lines with the i-kar loops clipped or a conjunct the font did not form."""
    return d == 0 if field in ('house', 'age') else d <= max(1, len(label) // 8)


def fix_khanda(text, reads):
    """The text layer stores khanda ta as 'ত্' (the text records: 'ৎ'), but some prints show a plain 'ত' there ('সনত' printed,
    'সনত্' stored; 'অভিজিৎ' printed as ৎ). When no engine read has 'ৎ' and 'ত' is closer to the reads, the label takes 'ত'."""
    if 'ৎ' not in text or any('ৎ' in r for r in reads): return text
    t = text.replace('ৎ', 'ত')
    return t if dist(t, reads) < dist(text, reads) else text


def rasterise(src, dst):
    import pymupdf
    d, o = pymupdf.open(src), pymupdf.open()
    for p in d:
        z = SCAN_W / p.rect.width
        pm = p.get_pixmap(matrix=pymupdf.Matrix(z, z), colorspace=pymupdf.csGRAY, alpha=False)
        q = o.new_page(width=pm.width, height=pm.height)
        q.insert_image(q.rect, stream=pm.tobytes('jpg', jpg_quality=JPEG_Q))
    o.save(dst)


def match(rec, hints):
    """The part's text record of this box: the EPIC of the record or of any engine read, exactly one hit. -> record or None."""
    cands = {(rec.get('epic') or '')} | {''.join((v.get('epic') or '').upper().split()) for v in (rec.get('line_reads') or {}).values()}
    hit = {c for c in cands if c in hints}
    return hints[hit.pop()] if len(hit) == 1 else None


def do_part(out, c, ac, part, hints, workers):
    split_ = 'heldout' if ac == HELD else 'train'
    pid = f'{ac}_{part}'
    stats = os.path.join(out, split_, 'parts', pid + '.stats.json')
    if os.path.exists(stats): return None
    wd = os.path.join(out, 'work', pid)
    shutil.rmtree(wd, ignore_errors=True)
    for d in ('pdf', 'dump', 'tmp'): os.makedirs(os.path.join(wd, d))
    os.makedirs(os.path.join(out, split_, 'lines'), exist_ok=True)
    st = collections.Counter(); t0 = time.time()
    p = M.get(c, PDF.format(ac=ac, part=part), os.path.join(wd, 'pdf', 'digital.pdf'))
    if not p: return {'no_pdf': 1}
    rasterise(p, os.path.join(wd, 'pdf', f'{pid}.pdf'))
    recs, _, cpu = M.run_engine([('S03-2027-DR', os.path.join(wd, 'pdf', f'{pid}.pdf'))], 2027, os.path.join(wd, 'dump'),
                                os.path.join(wd, 'tmp'), workers)
    rows = []
    for rec in recs:
        if rec.get('not_voter_box'): continue
        st['boxes'] += 1
        h = match(rec, hints)
        if not h: st['box_no_text_record'] += 1; continue
        lr = rec.get('line_reads') or {}
        cn = M.crnn_names(rec)
        if not cn: st['box_no_reads'] += 1; continue
        n = sum(1 for k in lr[cn[0]] if k.startswith('line') and k[4:].isdigit())
        roles = M.box_roles([lr[e] for e in lr], n) or []
        st[f'box_{n}_lines'] += 1
        lab = print_lines(h)
        # a role found once (the engine's own role finder); a 5th cut line is a split or half line (no role, or 'drop')
        crops = [(f'line{i}', r) for i, r in enumerate(roles) if r in M.NORMAL and roles.count(r) == 1]
        if rec.get('code') == 'Q' or rec.get('stampbox'): crops = []
        for key, role in crops + [('epic', 'epic'), ('serial', 'serial')]:
            field, text = M.FIELD[role], lab[role]
            reads = {e: lr[e][key] for e in lr if key in lr[e]}
            png = os.path.join(wd, 'dump', f"{rec['line_stem']}_{key}.png")
            if not reads or not os.path.exists(png): st['no_crop'] += 1; continue
            bad = sorted({ch for ch in text if ch not in M.CHARSET})
            if bad:
                st[f'drop_off_charset_{field}'] += 1
                for ch in bad: st['off_char_U+%04X' % ord(ch)] += 1
                continue
            d = dist(text, reads.values())
            lid = f"S03-2027-DR_{ac}_{part}_p{rec['page']:02d}_b{rec['box']:02d}_{key}"
            shutil.copyfile(png, os.path.join(out, split_, 'lines', lid + '.png'))
            rows.append(dict(img=f'lines/{lid}.png', text=text, field=field, epic=h['epic'], state='S03', ac=ac, part=part,
                             roll='S03-2027-DR', src='digital27', dist=d, box_lines=n, reads=reads))
            st[f'cand_{field}'] += 1
    os.makedirs(os.path.dirname(stats), exist_ok=True)
    with open(os.path.join(out, split_, 'parts', pid + '.jsonl'), 'w', encoding='utf-8') as f:
        for x in rows: f.write(json.dumps(x, ensure_ascii=False) + '\n')
    st.update(cpu_s=round(cpu, 1), wall_s=round(time.time() - t0, 1), cands=len(rows))
    json.dump(st, open(stats, 'w'))
    shutil.rmtree(wd, ignore_errors=True)
    return dict(st)


def pack(out):
    """parts/*.jsonl (every labelled crop) -> <split>/labels.jsonl (the kept ones); summed part stats + kept / dropped per field
    -> OUT/stats.json."""
    stats = {}
    for s in ('train', 'heldout'):
        d = os.path.join(out, s, 'parts')
        if not os.path.isdir(d): continue
        st = collections.Counter()
        with open(os.path.join(out, s, 'labels.jsonl'), 'w', encoding='utf-8') as fo:
            for f in sorted(os.listdir(d)):
                if f.endswith('.stats.json'): st.update(json.load(open(os.path.join(d, f)))); st['parts'] += 1
                elif f.endswith('.jsonl'):
                    for l in open(os.path.join(d, f), encoding='utf-8'):
                        r = json.loads(l)
                        t = fix_khanda(r['text'], list(r['reads'].values()))
                        if t != r['text']: st['khanda_ta_as_ta'] += 1; r.update(text=t, dist=dist(t, r['reads'].values())); l = json.dumps(r, ensure_ascii=False) + '\n'
                        if not keep(r['dist'], r['text'], r['field']): st[f"drop_far_{r['field']}"] += 1; continue
                        st[r['field']] += 1; st['lines_kept'] += 1; st[f"{r['field']}_box_{r['box_lines']}_lines"] += 1
                        st[f"{r['field']}_lbR5_exact"] += M.norm(r['reads'].get('crnn_lang_ben_r5_half_i8', '')) == r['text']
                        fo.write(l)
        stats[s] = dict(sorted(st.items()))
    json.dump(stats, open(os.path.join(out, 'stats.json'), 'w'), indent=1)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='~/data/ben-s03r'); ap.add_argument('--train', type=int, default=40)
    ap.add_argument('--heldout', type=int, default=6); ap.add_argument('--ocr-workers', type=int, default=3)
    ap.add_argument('--stop-file', default='')
    a = ap.parse_args(); out = os.path.expanduser(a.out); os.makedirs(out, exist_ok=True)
    c = M.s3(); rnd = random.Random(27)
    tr = [ac for ac in ACS if ac != HELD]
    acs = [tr[i % len(tr)] for i in range(a.train)] + [HELD] * a.heldout   # parts spread over the ACs, round robin
    os.makedirs(os.path.join(out, 'work'), exist_ok=True)
    hints, picked = {}, collections.defaultdict(set)
    for ac in acs:
        if a.stop_file and os.path.exists(a.stop_file): break
        if ac not in hints:
            h = M.get(c, HINT.format(ac=ac), os.path.join(out, 'work', f'hint_{ac}.jsonl.gz'))
            hints[ac] = collections.defaultdict(list)
            for r in M.load_recs(h): hints[ac][int(r['part'])].append(r)
        part = rnd.choice(sorted(set(hints[ac]) - picked[ac])); picked[ac].add(part)
        hp = collections.defaultdict(list)
        for r in hints[ac][part]: hp[r['epic']].append(r)
        st = do_part(out, c, ac, part, {e: v[0] for e, v in hp.items() if len(v) == 1}, a.ocr_workers)
        print(time.strftime('%H:%M:%S'), ac, part, json.dumps(st) if st else 'done before', flush=True)
    print(json.dumps(pack(out), ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
