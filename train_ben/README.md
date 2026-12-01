# train_ben: Bengali CRNN-CTC line reader (training, export, Vast)

This folder trains a Bengali line reader of the same family as the lbR5 models. The engine (`eciocr/prod/eci_ocr.py`, class
`Engines`) loads the result with no change.

## Files

| File | What it does |
|---|---|
| `crnn.py` | Model (sizes `q`, `half`, `3q`, `base`, `big`, `xl`), charset, NFC text, engine input, greedy CTC decode, augmentations |
| `train_crnn.py` | Training: mixed precision on CUDA, cosine LR, checkpoint each epoch, resume, `best.pt` by val line accuracy |
| `export.py` | `best.pt` to `crnn/` (fp32 ONNX) and `crnn_i8/` (int8 static QDQ), then a parity check fp32 against int8 |
| `onnx2pt.py` | lbR5 ONNX (fp32 or int8) to torch weights, for `--init` |
| `synth_lines.py` | Synthetic Bengali lines for the CPU smoke test only |
| `vast/launch.py` | Finds the cheapest offer, rents it, copies code and data, starts training in tmux (`--dry-run`: read only) |
| `vast/watchdog.py` | Budget guard. Destroys `trideep-ben-*` boxes over budget |
| `vast/box_setup.sh` | Sets up a fresh Vast box (pytorch image, CUDA 12.x) |
| `vast/fetch_results.sh` | Copies `/root/out` of a box to `~/data/ben-train-runs/<label>` |

## Data format

- One folder per data set: `labels.jsonl` with one JSON object per line: `{"img", "text", "field", "epic", ...}`.
- The image is at `DIR/<img>` or at `DIR/lines/<img>`. Use grey or colour PNG line crops on a white background.
- The trainer normalises the text to NFC and removes ZWJ and ZWNJ. It drops lines with characters outside the charset.
- The charset is `models/lang_ben_r5_half_i8/charset.json` (186 characters, index 0 of the output is the CTC blank).
- `--data A:n,B` uses n random lines of A and all lines of B in each epoch. `--val DIR` is a separate folder.

## Engine match

- Input `x` is (batch, 1, 48, width). Each crop gets 5 px of white on each side. The crop is resized to height 48 (cubic,
  width 8 to 800), inverted and divided by 255. The batch is padded with zeros to a width that is a multiple of 4.
- Output `y` is logits (batch, width / 4, 187). The engine decodes frames 0 to width // 4 and uses `charset[k - 1]`.
- The test `test_input_and_decode_match_engine` in `tests/test_train_ben.py` compares this with `Engines._crnn_batch`.
- The CTC loss uses the same frames that the engine decodes.

## Smoke test on the box (CPU, no GPU)

1. Install the packages:
   `~/.venvs/eci/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu` and `pip install onnx onnxscript`.
2. Install the fonts: `sudo apt install fonts-beng fonts-noto-core`.
3. Make the lines:
   `python train_ben/synth_lines.py ~/data/ben-train-smoke/syn 600` and `... ~/data/ben-train-smoke/val 120 --seed 2`.
4. Train: `python train_ben/train_crnn.py --data ~/data/ben-train-smoke/syn --val ~/data/ben-train-smoke/val --size half --epochs 1 --bs 32 --out ~/data/ben-train-smoke/out_half --workers 4`.
5. Export: `python train_ben/export.py ~/data/ben-train-smoke/out_half --calib 100 --parity 120`.
6. Run the tests: `python -m pytest -q tests/test_train_ben.py`.

Smoke results (1 December 2026, 8 CPU):

- Size `half` from zero: 600 lines, 1 epoch in 12 s (47 lines/s). The model reads nothing yet, as expected.
- Size `half` with `--init models/lang_ben_r5_half_i8`: val line accuracy 56.7 % before, 90.8 % after 1 epoch.
- int8 against fp32, same text: 98.3 % (trained model) and 100 % (untrained model) of 120 crops.
- `Engines([... /crnn_i8, ... /crnn])` loads both. `_crnn_batch` reads 40 crops with the same text as `export.py`.

## Start from lbR5 (`--init`)

- `--init models/lang_ben_r5_half_i8` converts the lbR5 ONNX to torch weights (`onnx2pt.py`). `--size` must be the same
  (`half` or `q`).
- The ONNX export folded BatchNorm into the convolutions. The trainer sets each BatchNorm from 20 val batches.
- The converted model reads the same text as the int8 lbR5 file on 58 of 60 (half) and 59 of 60 (q) crops.
- `--init OUT/best.pt` continues from an earlier run of the same size.

## GPU training on Vast

The Vast account is Sarthak's. trideep's limit is US$25. The baseline and `stop_at_usd` are in `~/.config/s1d/vast-budget.txt`.

1. Start the watchdog in tmux. Do this first: `launch.py` refuses to rent without it.
   `tmux new -d -s vastwd ~/.venvs/eci/bin/python train_ben/vast/watchdog.py --max-hours 6`
2. Make a data tar. Put the train and val folders at the top: `tar -cf ~/data/ben.tar -C ~/data/ben-lines train val`.
3. Do a dry run: `~/.venvs/eci/bin/python train_ben/vast/launch.py --dry-run --hours 2`.
4. Rent and start:
   `~/.venvs/eci/bin/python train_ben/vast/launch.py --name base1 --hours 2 --data-tar ~/data/ben.tar --train "--data /root/data/train --val /root/data/val --size base --epochs 10 --bs 128 --lr 1e-3 --amp --workers 12"`.
   For a presigned URL, set `DATA_URL=...` in the environment and do not give `--data-tar`.
5. Monitor: use the ssh command that `launch.py` prints, then `tail -f /root/out/train.jsonl`.
6. Fetch: `train_ben/vast/fetch_results.sh trideep-ben-base1`. You can fetch again during the run.
7. Destroy the box: `vastai destroy instance <ID> -y` (the watchdog does it too at the budget limit or after `--max-hours`).
8. Export on the box at home: `python train_ben/export.py ~/data/ben-train-runs/trideep-ben-base1 --val ~/data/ben-lines/val`.
9. Copy `crnn_i8/` to `models/<name>/`. The engine names a model `crnn_<folder name>`.

Rules in the scripts:

- The label is always `trideep-ben-<name>`. Never use `eci-`: the owner's tools destroy `eci-*` boxes.
- `launch.py` refuses to rent when the estimate (watchdog spend + offer price x `--hours`) reaches `stop_at_usd`.
- The watchdog destroys every `trideep-ben-*` box when its spend estimate reaches 22 USD or the account credit drops 24 USD.
- The watchdog never touches a box without the `trideep-ben-` label. Its log is `~/data/vast-watchdog.log`.
- No GitHub token goes to the box. `launch.py` copies a `git archive` of `train_ben/` and the lbR5 models (6 MB).

## Cost estimate (400,000 lines x 10 epochs = 4 million lines)

Dry run on 1 December 2026: the cheapest offer was an RTX 3090 in the United States at US$0.219/h (20 CPUs). The cheapest
RTX 4090 was in Vietnam at US$0.398/h.

| Size | GPU | Training speed (estimate) | Training | Wall time with setup | Cost |
|---|---|---|---|---|---|
| base | RTX 4090 | 2,000-3,000 lines/s | 25-35 min | about 1 h | about US$0.40 |
| half | RTX 4090 | 5,000-8,000 lines/s | 10-15 min | about 0.5 h | about US$0.20 |
| base | RTX 3090 | 1,200-1,800 lines/s | 40-55 min | about 1.3 h | about US$0.30 |
| half | RTX 3090 | 3,000-5,000 lines/s | 15-25 min | about 0.7 h | about US$0.15 |

- The base model needs about 21 GFLOP for each line in training (forward and backward, crop width 400). This box measured
  the forward pass at 11.5 lines/s on one CPU core, which agrees with that number.
- The estimate assumes 40-60 TFLOPS on a 4090 in fp16. The real number is in `train.jsonl` (`lines_s`) after epoch 0.
- The loader is not the limit: augmentation runs at about 5,600 lines/s on one CPU core (small crops).
- Set `--hours` to two times the estimate. The watchdog `--max-hours` stops a box that runs too long.

---

## train_ben: Bengali line data for the West Bengal (S25) CRNN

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
