"""Parity run of one reprint PDF with a model set, as ocr-any runs it (set env, stage1, --lang, set args, --draft-records)
(kl-final, 2026-12-01). Run from the family checkout:
  python vast/cpu_parity.py DIR [SET] [--tessdata DIR]    DIR has f2.pdf, draft.jsonl, hints.jsonl; writes DIR/out.jsonl"""
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hi_common as H  # noqa: E402

d = sys.argv[1]
name = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else "malH4"
ms = H.MODEL_SETS[name]
env = {k: v for k, v in os.environ.items() if not k.startswith("ECI_")}
env.update(H.set_env(ms))
cmd = [sys.executable, os.path.join(H.HERE, "eciocr", "prod", "eci_ocr.py"), f"{d}/f2.pdf", "--out", f"{d}/out.jsonl", "--workers", "4",
       "--ort-threads", "1", "--quiet", "--roll-year", "2026", "--hint-2027", f"{d}/hints.jsonl", "--stage1", str(H.set_stage1(ms, True)),
       "--lang", H.set_lang(ms)] + H.set_args(ms) + ["--draft-records", f"{d}/draft.jsonl"]
if "--tessdata" in sys.argv:
    cmd += ["--tessdata", sys.argv[sys.argv.index("--tessdata") + 1]]
for m in H.model_dirs(name):
    cmd += ["--crnn", m]
r = subprocess.run(cmd, env=env, capture_output=True, text=True)
print("parity eci_ocr exit", r.returncode, r.stdout[-300:], r.stderr[-300:])
sys.exit(r.returncode)
