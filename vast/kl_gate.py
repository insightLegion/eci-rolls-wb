"""CPU/GPU gate for the Kerala runs (kl-final, 2026-12-01): runs ocr_any_task.run_eci (the production command lines, set env,
draft first with cache, --draft-records) on the cases of CASES/cases.json and writes OUT/<case>.jsonl. Run on this server
(CPU reference) and on a GPU box (ECI_CRNN_GPU set by the caller); compare the two outputs record by record.
  python vast/kl_gate.py CASES OUT [--set malH4] [--tessdata DIR] [--jobs N]
cases.json: [{"name": "f2_70_50", "pdfs": [["S11-2026-FIR-2", "f2_70_50.pdf"]], "hints": "h70.jsonl.gz", "draft": "dr_70_50.jsonl"
              (optional: draft-roll records for --draft-records), "year": 2026}, ...]"""
import gzip
import json
import os
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hi_common as H  # noqa: E402
import ocr_any_task as O  # noqa: E402

cases_dir, out = sys.argv[1], sys.argv[2]
arg = lambda n, d=None: sys.argv[sys.argv.index(n) + 1] if n in sys.argv else d
name = arg("--set", "malH4")
ms, dirs = H.MODEL_SETS[name], H.model_dirs(name)
if arg("--tessdata"):
    real = O._run
    O._run = lambda cmd, env, timeout=3600: real(cmd + ["--tessdata", arg("--tessdata")], env, timeout)
os.makedirs(out, exist_ok=True)


def one(c):
    with tempfile.TemporaryDirectory() as tmp:
        hp = os.path.join(tmp, "hints.jsonl")
        with gzip.open(os.path.join(cases_dir, c["hints"]), "rb") as f, open(hp, "wb") as o:
            shutil.copyfileobj(f, o)
        pdfs = []
        for roll, fn in c["pdfs"]:      # the portal's file name matters (FinalRoll / DraftRoll in 'source')
            d = os.path.join(tmp, c.get("src_names", {}).get(fn, fn))
            shutil.copy(os.path.join(cases_dir, fn), d)
            pdfs.append((roll, d))
        dp = os.path.join(cases_dir, c["draft"]) if c.get("draft") else None
        recs, summs, cpu = O.run_eci(pdfs, hp, ms, dirs, c["year"], tmp, **({"draft_path": dp} if dp else {}))
    with open(os.path.join(out, c["name"] + ".jsonl"), "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return c["name"], len(recs), round(cpu, 1)


cases = json.load(open(os.path.join(cases_dir, "cases.json")))
with ThreadPoolExecutor(int(arg("--jobs", "3"))) as ex:
    for r in ex.map(one, cases):
        print(*r, flush=True)
