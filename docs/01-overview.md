# 1. Overview

## What the repo does

`eci-rolls` collects the electoral rolls that the Election Commission of India (ECI) publishes as PDF files, and turns them
into one table row per voter.

1. It downloads each roll PDF once from the ECI portal (voters.eci.gov.in) and stores it in the bucket `eci-rolls`.
2. It reads each voter box in the PDF with small neural line readers (CRNNs) and Tesseract. No LLM is used.
3. It writes one record per voter box, with a `flags` list for each field that the readers do not agree on.
4. It writes one Parquet file per assembly constituency (AC) and roll, and release tar files for the public copy.

Uttar Pradesh (UP, state code S24) came first: about 6.8 lakh PDFs and 54.8 crore rows over four rolls
(public page: labs.s1d.me/up-eci). After UP, the same engine was extended to the other states and languages.

## Why it is not like other families

A normal family (see the repo's `CLAUDE.md`) scrapes web pages on GitHub runners and stores JSON records. This family is
different in five ways:

| Normal family | eci-rolls |
|---|---|
| One or two projects | 16 projects on the hub (fetch, text layer, OCR, repair, Parquet, per region) |
| The task parses HTML | The task runs a full OCR engine (`eciocr/prod/eci_ocr.py`, about 2,000 lines) |
| Runs on the members' GitHub runners | OCR runs on rented Vast GPU boxes; the GitHub runners are no longer used for OCR |
| `setup_family.py` seeds the queues | Planners (`plan_*.py`) read the hub's Postgres and write the queue items; the owner seeds them |
| Small output | Terabytes of PDFs and crores of records in a separate bucket (`eci-rolls`) |

The repo also holds trained model files (`models/`, 459 MB), frozen "model sets" (`model_sets.json`), and measurement
scripts for rented boxes (`vast/`).

## Words you must know

| Word | Meaning |
|---|---|
| State code | ECI's code: S24 = Uttar Pradesh, S25 = West Bengal, S03 = Assam, U05 = Delhi |
| AC | Assembly constituency. West Bengal has 294, UP has 403 |
| Part | One polling-station area of an AC. One part = one PDF per roll. A West Bengal AC has about 250 parts |
| Roll | One published edition of the list, for example the SIR draft 2026 |
| SIR | Special Intensive Revision (2025-26). It has a draft roll (DR) and a final roll (FIR) |
| SSR | Special Summary Revision, the yearly update. SSR 2025 and SSR 2027 exist for some states |
| Roll id | `<state>-<year>-<type>`, for example `S25-2026-DR`, `S25-2026-FIR` |
| Voter box | One rectangle on a roll page: serial number, EPIC, name, relation, house number, age, gender, photo area |
| EPIC | The voter ID card number, for example `NEV2384428` or an old form `WB/03/001/204399` |
| Status code | A letter printed in a box, for example `Q` (under adjudication) or a deletion mark. Empty for a normal entry |
| Cover page | Page 1 of a part PDF. Section 4 prints the first and last serial and the totals of men, women, third gender |
| Text layer | Text that a PDF carries. Only the SSR 2027 draft rolls have one. All other rolls are scanned images |
| Hints | Records from the 2027 text layer, used to confirm OCR readings. West Bengal has no 2027 roll, so it has no hints |
| Flag | A field the engine could not confirm. Flagged readings are kept in full text, but not in the public copy |
| Model set | A frozen recipe in `model_sets.json`: which models, which switches, which gold scores |
| Gold set | Voter boxes that a person checked by hand. Used to measure accuracy. Not in git |

## Where the data is

| What | Where |
|---|---|
| Code | this repo |
| PDFs, OCR output, Parquet, releases | bucket `eci-rolls`, one folder per hub project (see [02-pipeline.md](02-pipeline.md)) |
| Hub records (one per PDF, part or AC) | Postgres `scrape_hub`, table `records`, filter by `project` |
| Queue state | Postgres `scrape_hub`, table `queue` |
| Gold sets, training data | on the owner's machines and Modal volumes, not in git |
