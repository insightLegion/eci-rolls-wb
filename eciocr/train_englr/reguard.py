"""reguard.py IN_DIR OUT_DIR : apply eng_lex_guard again (with this process's ECI_ENG_* env: LEX_P, LEX_IL, LEX_FILE, PDFVAR) to
the voter records of each eci_ocr output file (the guard only ADDS flags, so this equals a run with the extra guard; offline study)."""
import glob, json, os, sys
sys.path[:0] = ['/root/kit/repo/eciocr/prod', '/root/kit/repo/eciocr/ocr']
import eci_ocr as E
os.makedirs(sys.argv[2], exist_ok=True); n = 0
for f in glob.glob(sys.argv[1] + '/*.jsonl'):
    R = [json.loads(l) for l in open(f)]
    recs = [r for r in R if not r.get('not_voter_box')]
    import re as _re
    E.ensemble2.AGE_GAP = 2027 - int(_re.match(r'(\d{4})-', os.path.basename(f)).group(1))   # = eci_ocr --roll-year of the file
    if recs: n += E.eng_lex_guard(recs, *E.ENG_LEX_P)
    open(os.path.join(sys.argv[2], os.path.basename(f)), 'w').write(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in R))
print('new flags', n)
