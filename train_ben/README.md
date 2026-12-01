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
