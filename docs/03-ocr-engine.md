# 3. The OCR engine (`eciocr/prod/eci_ocr.py`)

## From a page to a record

1. **Page image.** The engine takes the largest image that the PDF page holds. It does not render the page again.
2. **Rescale.** Tall pages are scaled to 1,679 px high (`ECI_RESCALE_H`). Bengali sets turn this off (`0`).
3. **Boxes.** `eciocr/layout.py` finds the ruled grid of voter boxes (3 columns, usually 10 rows). A page without boxes
   (cover, map, summary) is skipped.
4. **Field lines.** `eciocr/ocr/segment.py` cuts each box into text lines: serial, EPIC, name, relation, house, age and
   gender. Bengali uses the same box template as English (`segment_eng`).
5. **Readers.** Each line is read by:
   - two or more CRNNs (ONNX files in `models/<name>/crnn.onnx`, int8, with `charset.json`);
   - Tesseract 5 (C API, through `TessAPI`), with the language of the roll.
6. **Vote.** A per-language parser (`eciocr/ocr/parse_<lang>.py`) turns each reader's lines into fields.
   `eciocr/ocr/ensemble2.py` chooses each field. The rule: a value always comes from a reader, never from a guess.
   - With a 2027 hint for the box's EPIC: the first reading that equals the hint is accepted.
   - Without a hint: the readers must agree and the field must pass its check (age range, EPIC form, and more).
   - A field that is not settled goes into `flags`. All readings stay in `readings`.
7. **Post steps per PDF.** Boxes that are not voters (`not_voter_box`), EPIC repair, the serial-number check, the draft
   fill of the final roll.

## The cascade (`--stage1 K`)

Tesseract costs most of the CPU time (about 63 % per page). The cascade saves it:

- With `--stage1 2`, the first 2 CRNNs read every box. Tesseract and the other engines read only the boxes where those
  CRNNs disagree, or where a check fails.
- With `--stage1 0`, every engine reads every box. More engines can disagree, so more fields get a flag.
- Without hints, a set gets `--stage1` only if it has `"stage1_nohint": true` (`hi_common.set_stage1`).

## Model sets (`model_sets.json`)

A model set is frozen. When a model or a switch changes, the owner adds a new set. Each set has:

| Key | Meaning |
|---|---|
| `models` | model folders in `models/`, in voting order |
| `sha256_16`, `charset_sha256_16` | checked before a run, so a changed file stops the run |
| `env` | every `ECI_*` switch the set uses (the task removes all other `ECI_*` variables) |
| `hints` | `required`, `none` or `optional` |
| `stage1`, `stage1_nohint` | the cascade (see above) |
| `lang`, `aux` | language, lexicons |
| `gold`, `about` | the gold scores and the owner's notes |

Sets per language (1 Dec 2026): HIN `v4a`, `j2Ps`, `j2Psf`, `j5r4`; ENG `engD`, `engJ`, `engK11`; TAM `tamH2`, `tamN2`;
MAL `malH2`, `malN2`, `malH4`; PAN `panH4`; **BEN `lbR5`**; ORI `oriN4s`; GUJ `gujR4` (held); TEL `telH2`.

The task picks the set in this order: hub setting `ocr_model_set_map`, hub setting `ocr_model_set`, then the item's
payload. Every output record names its set, its models' hashes, the switches and the code commit (`ocr_*` fields).

## How accuracy is measured

The owner keeps gold sets: voter boxes typed by hand, from ACs that the models were not trained on. The scores:

| Score | Meaning |
|---|---|
| record % | records with every field right |
| unflagged % | of the records with no flag, the share that is right |
| flag % | records with at least one flag |
| silent | records with no flag but a wrong field (the worst kind of error) |

A good set has a high record %, a high unflagged %, a low flag % and few silent errors. The flag % decides how much of the
data the public copy can show, because flagged readings are left out of it.

## Checks against the print

- **Serial check** (`serial_check` in each summary): the serial numbers must run from the first to the last with no gap.
- **Cover totals** (`printcheck.py`): the fetch task reads the totals printed on the cover. The OCR route does not compare
  its record count with these totals. The text-layer route does (`ssrtext_task.py`).
