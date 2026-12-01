# train_ben: Bengali line data for the West Bengal (S25) CRNN

`make_lines.py` makes a line data set for a CRNN-CTC line reader. The crops come from West Bengal electoral rolls: the SIR 2026 rolls and the SSR 2025 rolls.

## How the crops are made

- The script runs the production engine on each part. It uses `ocr_any_task.run_eci` with model set `lbR5` and `--stage1 0`, as production does.
- The opt-in hook `ECI_LINE_DUMP=DIR` in `eciocr/prod/eci_ocr.py` (about line 1545) writes every line crop as a PNG. It also adds every engine's raw line text to the record (`line_reads`). The engine itself does not change.
- `run_eci` removes `ECI_*` variables from its environment. For this reason, the script wraps `ocr_any_task._run` and adds the hook only to its own runs.
- The PNG is the crop that the CRNN gets before its 5 px pad and its resize to height 48.
- On a test part (AC 1, part 1, 2026), the local run gave the same flags and values as production for 1,570 of 1,573 boxes.

## Labels

The line text is the CRNN majority read, with the value part replaced by the confirmed value. It keeps the label prefix, for example `নাম : `. The script writes the text in NFC. It drops a line that has a character outside `models/lang_ben_r5_half_i8/charset.json` and counts it in the item statistics.

| `src` | Rule |
|---|---|
| `agree` | The field has no flag in this record, so all engines agreed. The script keeps 1 in 4 name and relation lines, and 1 in 8 house, age, EPIC and serial lines. |
| `xroll` | The field has a flag here, but the same EPIC has no flag for it in another S25 roll of the same AC and part (2026 DR or FIR, 2025 DR or FIR). The value must be plausible (see below). The script keeps all of these lines. |

A value V from another roll is plausible for a crop when one of these is true:

- An engine read V exactly.
- The label is within Levenshtein distance 2 of the CRNN majority read, and the two CRNNs do not agree with each other.

Notes on the rules:

- When the two CRNNs agree on a different text, the other roll usually printed a different spelling (for example `নিমল` here and `নির্মল` there). The script drops these lines.
- The age changes from one roll year to the next. For this reason, an age value comes only from a roll of the same year.
- A box with code Q, a stamp or a wrap line gives `xroll` lines only. A wrap line is any line after `line3`.
- A flagged EPIC gets a value only when exactly one EPIC that the engines read has no flag in another roll, with a name within distance 2.
- A crop that is the same pixel for pixel in the draft roll and the final roll is written once.

## Output

The output is in `~/data/ben-lines`, outside git. It has two splits:

- `train/`
- `heldout/`: the held-out ACs, where `ac % 10 == 7`. These ACs are never in `train`.

Each split has `labels.jsonl` and `lines/*.png`. One row of `labels.jsonl`:

```json
{"img": "lines/<id>.png", "text": "নাম : ...", "field": "name|relation|house|age|epic|serial", "epic": "...", "state": "S25",
 "ac": 12, "part": 34, "roll": "S25-2026-DR", "src": "agree|xroll", "reads": {"crnn_lang_ben_r5_half_i8": "...", ...}}
```

- `reads` holds each engine's raw text for the crop: both CRNNs (full greedy decode) and Tesseract.
- `img` includes `lines/`. The loader in `eciocr/train_englr/j4r3_crnn_box.py` reads `{dir}/lines/{img}`. A loader of that kind must remove the `lines/` prefix first.

### First build (2 Dec 2026)

- The build stopped on request when the train set had about 250k lines.
- It made 255,450 train lines from 236 items and 20,830 held-out lines from 18 items.
- No line had a character outside the charset.
- The CPU time was about 128 s for each item (2 rolls of one part).
- The tars are in the bucket at `from-box/ben-lines/ben_train.tar` (985 MB) and `from-box/ben-lines/ben_heldout.tar` (79 MB).
- `stats.json` gives the counts for each field and `src`.

In 22 SIR 2026 parts, production Tesseract returned empty text for many lines. Production flagged those fields, but the local run did not. The labels use the local run's flags, so the labels and crops agree.

`heldout_boxes.jsonl` holds 400 random voter boxes from held-out ACs, for a gold set that people check by hand later. Each row has the PDF key, page, box, bbox and the record values. The PDFs are in `gold_pdfs/`. Each held-out item gives 20 candidate boxes. Two parts (`values_from`) use the production records, because the run stopped early.

## Run

```sh
set -a; . ~/.config/s1d/eci-rolls.env; set +a
~/.venvs/eci/bin/python -I train_ben/make_lines.py run --out ~/data/ben-lines --jobs 2 --ocr-workers 3   # resumable; touch OUT/STOP to stop
~/.venvs/eci/bin/python -I train_ben/make_lines.py pack --out ~/data/ben-lines                          # labels.jsonl, tars, stats.json
~/.venvs/eci/bin/python -m pytest -q tests/test_make_lines.py
```

- The script processes items in rounds: one part of each AC and roll group per round. If the run stops early, the data still covers all ACs.
- Each item takes about 50 s wall time and 110 to 170 s CPU, with 3 OCR worker processes.
- The venv needs `boto3`.
