# 2. Pipeline: from a PDF to a Parquet file

## The stages

```
ECI portal ──fetch──▶ PDF in bucket ──ocr-any──▶ records (jsonl.gz) ──repair──▶ ──parquet-any──▶ Parquet per AC ──▶ release tar
                 │                         ▲
                 └─ printcheck (cover      └─ 2027 text layer (ssrtext / textlayer) gives "hints" where it exists
                    totals, page count)
```

1. **Fetch.** `fetch_hi_task.py` asks the portal for the part list of an AC, then downloads each part PDF from its fixed
   public path. It reads the cover totals with `printcheck.py` to check that the set of parts is complete.
2. **Text layer.** For SSR 2027 draft rolls only: `ssrtext_task.py` (and `textlayer_task.py` for UP) parse the PDF text.
   These records are exact, and they become "hints" for the OCR of the older rolls of the same AC.
3. **OCR.** `ocr_any_task.py` runs `eciocr/prod/eci_ocr.py` on the draft roll, then on the final roll of the same part. The
   draft's readings are a cache for the final roll (most boxes are the same).
4. **Repair.** `hi_common.repair_part` (inside the OCR task) and `repair_any_task.py` fix known gaps: serial-number gaps, and
   entries that the final roll deleted (`deleted_in_final`). Each repair is marked in the record.
5. **Parquet.** `parquet_any_task.py` joins all parts of one AC into `parquet/<state>/<roll id>/<lang>/ac_<n>/data.parquet`.
6. **Release.** The public tar files are in `eci-rolls-all-parquet/release/<state>/`. The `hashed/` copies replace names,
   relatives' names, EPIC and house numbers with keyed BLAKE2b tokens. **The code that makes the hashed copy is not in this
   repo.**

## Projects and tasks

All tasks are in `scrape.json`. The projects of the current (all-state) pipeline:

| Project | Task, script | Queue key | Bucket output (under the project folder) |
|---|---|---|---|
| `eci-rolls-all-cdn` | `fetch-hi`, `fetch_hi_task.py` | `<roll id>/<ac>` | `pdf/<roll id>/<ac>/<file>.pdf`, `parts/<roll id>/<ac>.json`, `printcheck/<roll id>/<ac>.json` |
| `eci-rolls-ssr-text` | `ssrtext`, `ssrtext_task.py` | `<roll id>/<ac>` | `text/…`, `hints/…`, `parquet/…` |
| `eci-rolls-all-ocr` | `ocr-any`, `ocr_any_task.py` | `<state>/<lang>/<ac>/<part>` (SIR), `<state>/<lang>/<roll>/<ac>/<part>` (other rolls) | `ocr/<state>/<lang>/<ac>/<part>.jsonl.gz` and `.summary.json` |
| `eci-rolls-all-parquet` | `parquet-any`, `parquet_any_task.py` | `<state>/<lang>/<ac>` | `parquet/<state>/<roll id>/<lang>/ac_<ac>/data.parquet`, `release/…` |

The `-hi-*` projects do the same for the Hindi states, and the `-up-*` projects are the first UP pipeline. The old UP
scripts (`ocr_task.py`, `plan.py`, `textlayer_task.py`, `repair_task.py`, `parquet_task.py`, `modal_ocr.py`) stay in git, but
new work does not use them.

## Hub records

- Fetch: one record per PDF (`<roll id>/<ac>/<part>`: bytes, sha256, pages) and one per AC (`<roll id>/<ac>`: part list,
  missing parts, completeness).
- OCR: one record per item, with the same id as the queue key. It holds per-PDF counts: `records`, `flag_rate`,
  `serial_check`, `worker_s_total`. The full per-PDF summary (flags by field, stage times) is only in the bucket
  `.summary.json`.

## Planners

The planners decide what to OCR, with which model set. They read the hub's Postgres through `psql` and write a JSON file of
queue items. The owner seeds the items. Only `plan.py` (UP) seeds by itself, from the `plan` workflow.

| Planner | Seeds into | Notes |
|---|---|---|
| `plan_cdn_all.py` | `eci-rolls-all-cdn` | fetch items for all non-Hindi states |
| `plan_lang_ocr.py` | `eci-rolls-all-ocr`, `eci-rolls-all-parquet` | language per AC; model set per language (`lbR5` for Bengali); `HOLD` keeps a state out until `--release STATE` |
| `plan_hi_ocr.py`, `plan_form_ocr.py` | `eci-rolls-hi-ocr` | Hindi rolls; hints where the 2027 roll exists |
| `plan_form_lang_ocr.py`, `plan_sir_reprint.py` | `eci-rolls-all-ocr` | English form-route rolls, Kerala reprints |

## Workflows

- `check.yml`: the tests (`pytest tests`, about 150 offline tests) and one `scrape-check` of the UP fetch task. No OCR run
  is tested in CI.
- `setup.yml`: applies `family.py` to the hub (input `projects`).
- `plan.yml`: UP planner every 20 minutes.

## Try it on the box

```bash
python3 -m venv ~/.venvs/eci && ~/.venvs/eci/bin/pip install -r requirements.txt pytest \
  "scrape-hub-client @ git+https://github.com/s1d-labs/runner@sdk-stable#subdirectory=sdk"
sudo apt install tesseract-ocr-ben            # plus -hin, -eng; the engine needs the language you read
~/.venvs/eci/bin/python -m pytest tests -q
```

One West Bengal part PDF (30 pages) takes about 30 s on the box with 3 worker processes (see [05-west-bengal.md](05-west-bengal.md)).
