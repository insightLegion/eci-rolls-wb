# eci-rolls-wb

Private working copy of `s1d-labs/eci-rolls` for the West Bengal (S25) Bengali electoral rolls: OCR accuracy, cover-total
checks and GPU training of the Bengali line readers. Made on 1 Dec 2026, at the owner's request.

- Source: `s1d-labs/eci-rolls` commit `2ac0889` (owner: Sarthak). The engine, the models in `models/` and the measurements in
  `docs/GPU_RESULT.md` are the owner's work. The upstream README is `README-upstream.md`.
- Not copied: the hub workflows (`.github/`). This repo does not run as a pool family. The hub projects stay in `s1d-labs/eci-rolls`.
- Data: bucket `eci-rolls` (read key from the owner). Nothing from the bucket is stored in this repo.

## Start here

1. Read [docs/README.md](docs/README.md): a beginner guide to the pipeline, the OCR engine and the state of West Bengal.
2. Set up: `python3 -m venv ~/.venvs/eci && ~/.venvs/eci/bin/pip install -r requirements.txt pytest`, then
   `sudo apt install tesseract-ocr-ben` and `~/.venvs/eci/bin/python -m pytest tests -q`.

## Changes in this repo (after the import)

- `docs/`: the beginner guide, the West Bengal findings and the future scope.
- `ECI_SERIAL_SUFFIX` (`eciocr/prod/eci_ocr.py`, default off) and `tests/test_serial_suffix.py`.
- Model set `lbR5s` = `lbR5` + `stage1_nohint` (not gold-scored).

## Credit

Work in this repo by Trideep Sasmal ([InsightLegion](https://github.com/insightLegion)).
