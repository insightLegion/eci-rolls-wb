# 6. Future scope

Work that can come next for West Bengal (S25) and the Bengali engine, most valuable first. Items 1-3 need no GPU and no
spend. Items 4-6 need GPU time, which costs money and needs the owner's approval.

## 1. Use the validated cascade for `lbR5` (no new model)

`lbR5` was scored on gold with `stage1 2`, but production runs it with `--stage1 0` (the set has no `stage1_nohint`). On the
parts tested, `stage1 2` gives the same values, far fewer flags and less CPU. See [05-west-bengal.md](05-west-bengal.md).

- The set `lbR5s` (`lbR5` plus `"stage1_nohint": true`) is in `model_sets.json`. No planner uses it yet.
- The set `lbR5sm` (`lbR5s` plus `ECI_BEN_S1_RISK=মু`) also sends names with মু to Tesseract. On the hand-checked set it
  has 2 silent errors (`lbR5s`: 5) for 3 % more CPU. See [05-west-bengal.md](05-west-bengal.md), Finding 4.
- Run the owner's gold sets v1.1 and v2 with it, to get the record, unflagged, flag and silent numbers.
- If the gold numbers hold, OCR S25 again with the new set. It costs about 37 % less CPU than the first run.

## 2. Cover-total reconciliation for image rolls

The OCR route does not compare its record count with the totals on the cover page. A check per PDF:

- records with no status code = cover total (draft and final);
- records with gender male / female / third gender = the cover's split (needs `printcheck` to keep the split);
- a part where the numbers differ goes to a review list.

`printcheck.py` already reads the cover. For S25 it ran on 43 of 588 AC-rolls only (the fetch was `probe_only`).

## 3. Fix the serial check of the SSR 2025 rolls

Every SSR 2025 PDF of S25 fails the serial check (a "last" serial far above the record count). The serial reading or the
check does not fit that roll's layout yet. See [05-west-bengal.md](05-west-bengal.md).

## 4. Raise held-out accuracy to 97 % or more (GPU training)

The held-out gold v2 (300 boxes, 10 ACs) gives 94.67 % record accuracy for `lbR5`. Ways to raise it:

- more real West Bengal lines as training data: lines where both CRNNs and Tesseract agree, from the 150,000 parts already read;
- synthetic lines: Bengali names in the roll's font (the print uses one font family), with the same noise and scale;
- a third CRNN with a different shape (wider, or a transformer line reader like `vast/train_line5.py`), so the vote has
  three independent readers;
- a Bengali `ECI_LINE5_CRNN` to take Tesseract's place, which also removes the CPU limit;
- exact labels from digital rolls: Assam (S03) ACs 114-126 print Bengali rolls, and their 2027 drafts have a text layer
  (`eci-rolls-all-cdn/pdf/S03-2027-DR/`). Render the pages, cut the lines and use the text as the label. The Gujarati
  models of `eci-ocr-fast` are trained in this way. The font (SolaimanLipi) is not the West Bengal print font, so mix these
  lines with real West Bengal lines.

Tested and not useful (2 Dec 2026): OCRia-nano-1 `rec_world` reads 33 % of the Bengali val lines exactly (names 29 %).

Each new model must keep the rules of the repo: int8 ONNX, a new frozen set, gold scores before any production run.

## 5. Older West Bengal rolls (for example 2002)

The 2002 rolls that the SIR uses as a reference are not in the bucket. Some of them use old non-Unicode Bengali fonts, so
their text layer is garbage and they must be rendered and read by OCR. This is a new fetch source and a new layout. Check
with the owner first, because the SIR mapping may be done by another member.

## 6. Speed on GPU boxes

The CPU (Tesseract) limits each box. Item 1 removes most Tesseract calls for Bengali. A Tesseract replacement (item 4) would
move the limit to the GPU, where a CRNN reads about 20,000 lines per second.
