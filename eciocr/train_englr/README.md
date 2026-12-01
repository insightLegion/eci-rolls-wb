# eng-lowres round (2026-11-30): English 150 dpi rolls (2024 / 2025: S13, S01, S02; engK11)

Facts:
- The 2024 / 2025 English roll PDFs of S13, S01, S02, S05, S03 embed 1239 x 1754 px page images (150 dpi). The S13 GE 2024
  final roll embeds 1983 x 2806 px (240 dpi). The SIR 2026 rolls of S01 / S02 / S13 are 240 dpi.
- Truth for a low-res record = the high-res twin of the same voter (EPIC): S13 GE 2024 of the same part (engK11 run here),
  S01 / S02 SIR 2026 production output of the same AC (draft roll records only). `truth.py`, `score.py`, `mkadj.py`.
- Training lines = real low-res line crops (production cut, `ECI_LINE_DUMP`) labelled with the twin value (`labels.py`).
- Box steps: `box_setup.sh`, `modal_to_box.sh` / `m2b_one.sh` (training tars from Modal eci-crnn), `run_set.py`, `evalset.sh`,
  `box_train.py` + `j4r3_crnn_box.py` (job4 round-3 trainer, own /tmp dir per run), `post.sh` (int8 = job4 quant.py).
- Results and numbers: models2/eng/NOTES, section "Round low-res, 2026-11-30".
