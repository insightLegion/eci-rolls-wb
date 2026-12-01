# 4. GPU boxes and model training

## Why GPU boxes

The pool's GitHub runners can no longer run the OCR (see `docs/GPU_RESULT.md`). The owner rents GPU boxes on Vast.ai
instead, with a spend limit. Each box joins the hub with a server token and takes `ocr-any` items like a runner.

## How a box works

1. `vast/launch.sh` (run from the owner's machine) rents a box with the label `eci-*`, copies a git bundle of the `gpu`
   branch, the gold pages (`gold.tgz`) and the hub token, then runs `vast/box_setup.sh`.
2. `box_setup.sh` installs Tesseract 5.3.4, onnxruntime-gpu 1.32 and TensorRT, and starts the CRNN servers
   (`eciocr/prod/gpu_crnn.py`, 2 to 4 per GPU).
3. **Gold gate.** `vast/gold_run.py` reads the gold pages on the new box. `vast/gold_gate.py` compares the output with the
   reference in `vast/ref/`. If any unflagged value differs, the box takes no work.
4. `vast/workers.py` runs several copies of `ocr_any_task.py`. Each OCR process sends its line crops to a GPU server over a
   Unix socket (`ECI_CRNN_GPU`). The CPU still runs page cutting, Tesseract and the rules.

## Speed (owner's measurements, 28 Nov 2026, Hindi sets)

| Box | Voter pages/s | US$ per million pages |
|---|---|---|
| CPU only, same box | 3.4 | 41.9 |
| 1x RTX 4090, TensorRT fp16 | 15.3 | 9.4 |
| 1x RTX 4090, hub production | 26.3 | 5.45 |
| 3x RTX 5060 Ti, hub production | 47.0 | 3.69 |

A CRNN alone runs at about 20,000 line crops per second on a 4090 with TensorRT fp16. The CPU (Tesseract) is the limit, not
the GPU. So a box with fast CPU cores per dollar is the best choice, and anything that skips Tesseract speeds up the whole
pipeline.

## The models

- A CRNN here is 7 convolution blocks with batch norm, a bidirectional LSTM, and a CTC output. Input lines are 48 px high.
  Sizes: base, big, 3q, half, xl (`eciocr/train_englr/j4r3_crnn_box.py`).
- Training: PyTorch on a GPU box or on Modal. Export to ONNX, then int8 quantisation with about 600 calibration crops
  (`eciocr/train_englr/post.sh`; the script `quant.py` is on the boxes, not in git).
- Labels come from text layers (exact), from the high-resolution twin of a low-resolution page, from pseudo-labels that two
  readers agree on, and for some languages from lines that an LLM labelled. Production never calls an LLM.
- Bengali `lbR5`: two CRNNs (`lang_ben_r5_half_i8`, `lang_ben_r5_q_i8`), trained on Assam 2027 text-layer lines (same
  script), pseudo-labelled West Bengal lines and LLM-labelled lines.
- `vast/train_line5.py`: a newer ResNet + Transformer line reader that can replace Tesseract (`ECI_LINE5_CRNN`), trained on
  Tesseract's own readings. Not used for Bengali yet.

## What is not in git

The training scripts of most rounds, the training data, the gold sets (`gold.jsonl`), the cross-roll repair tool
(`tools/xroll_repair.py`) and the release (hashing) step are on the owner's machines. To retrain a model you need them from
the owner.
