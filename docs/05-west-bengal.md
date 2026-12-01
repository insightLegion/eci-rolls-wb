# 5. West Bengal (S25): current state, 1 Dec 2026

## What is done

West Bengal has 294 ACs. Its rolls are in Bengali, with Latin digits and EPIC numbers. There is no 2027 roll with a text
layer, so the OCR has no hints.

| Roll | PDFs read | Records | Status |
|---|---|---|---|
| SIR draft 2026 (`S25-2026-DR`) | 74,713 | 66.6 million | OCR done, Parquet done, release tar and hashed tar in the bucket |
| SIR final 2026 (`S25-2026-FIR`) | 74,713 | 66.5 million | the same |
| SSR draft 2025 (`S25-2025-DR`) | 75,238 | 71.3 million | OCR done, Parquet being written (1 Dec) |
| SSR final 2025 (`S25-2025-FIR`) | 75,239 | 71.9 million | the same |

Source: hub project `eci-rolls-all-ocr`, items `S25/BEN/...` (149,952 done, 6 failed on 1 Dec). Record counts include
entries with a status code and repair entries.

The bucket also holds West Bengal rolls that were fetched but are not in this table: GE 2024 final, by-election rolls 2025
and 2026, the SIR final reprint (`S25-2026-FIR-2`) and supplements (`eci-rolls-all-form/pdf/`).

## The Bengali model set `lbR5`

- Two int8 CRNNs (`lang_ben_r5_half_i8`, `lang_ben_r5_q_i8`) and Tesseract `ben`.
- Owner's gold scores: gold v1.1 (688 boxes) with cross-roll repair: 97.53 % record, 99.67 % unflagged, 11.19 % flagged,
  2 silent. Held-out gold v2 (300 boxes, 10 ACs not used before): 94.67 % record, 97.37 % unflagged, 11.33 % flagged, 7 silent.
- The owner accepted it below the 97 % record target, because the unflagged records are about 97-100 % right.

## Finding 1: production does not run the cascade that was scored

`lbR5` has `"stage1": 2` but no `"stage1_nohint": true`. Without hints, `hi_common.set_stage1` then gives `--stage1 0`, so every
engine reads every box. Each part summary in the bucket shows `"stage1": 0`.

Result in production: **87-90 % of all S25 records have at least one flag** (hub `flag_rate`, weighted by records, all four
rolls). In the part summaries, most flags are on `house_no`.

Cause, seen on the print: house numbers like `n0190` or `এন0015` mix Latin and Bengali. Both CRNNs read them right, and
Tesseract `ben` reads the Latin `n` as `17` or `1`. The disagreement flags the field.

Test on the box (1 Dec 2026): the production function `ocr_any_task.run_eci` on four parts, with the set as it is (`stage1 0`)
and with `stage1_nohint` added (`stage1 2`):

| Part (AC/part) | Records | Flagged, stage1 0 | Flagged, stage1 2 | CPU-s, 0 → 2 | Value differences |
|---|---|---|---|---|---|
| 1/1 draft | 783 | 85.6 % | 6.9 % | 86 → 54 | 0 |
| 89/195 draft + final | 2,560 | 86.4 % | 12.9 % | 187 → 138 | 0 |
| 150/10 draft + final | 618 | 59.1 % | 9.1 % | 40 → 29 | 0 |
| 280/50 draft + final | 2,327 | 84.3 % | 16.4 % | 162 → 120 | 0 |

- The values are the same in both modes. Only the flags change.
- I checked 32 records by eye whose flags `stage1 2` removes (16 in AC 1, 16 in the final roll of AC 89). All 32 are right.
- Boxes with a `Q` stamp keep their flags in both modes.
- This is an indicator, not a gold score. The owner's gold sets must confirm it before a new run.

Why it matters: the public copy leaves out the readings of flagged fields. With 87-90 % of records flagged, most house numbers
and many names of West Bengal are not in the public copy, although the readings are right.

## Finding 2: the SSR 2025 serial check fails on every PDF

All 75,238 SSR 2025 draft PDFs and 75,239 final PDFs fail `serial_check` (`records_equal_last` false). In AC 1 part 1:

- 742 of 805 serial numbers (92.2 %) are exact. 63 have extra leading digits: `71` for 1, `773` for 3, `7728` for 28.
- The 2025 print draws the serial frame with a different width in each box. A frame edge is probably read as `7`.
- The check takes the highest serial as the last one, so one bad reading fails the whole PDF.

## Finding 3: cover totals are not compared with the OCR records

`printcheck.py` reads the cover totals at fetch time, but the S25 fetch ran in `probe_only` mode. Only 43 of 588 AC-rolls
(18 draft, 25 final) have printed totals in `printcheck/`. The OCR route never compares its count with them.

First comparison (hub record counts vs printed totals, 6,188 parts):

- Draft 2026: 2,516 of 2,542 parts (99.0 %) equal the cover total. 26 parts have 1-5 records more.
- Final 2026: the OCR count is higher in most parts, because the final roll prints entries under a `Q` stamp and the
  repair adds deleted entries. In AC 89 part 195, the 1,071 final records without a status code equal the cover's 1,071.

Rule test on the bucket records (808 parts counted on 1 Dec; records with `not_voter_box` left out):

| Rule | Draft 2026 (182 parts) | Final 2026 (626 parts) |
|---|---|---|
| all records | 98.35 % equal | 62.62 % equal |
| minus repair entries (`deleted_in_final`) | 98.35 % | 71.57 % |
| minus repair entries, minus code `Q` | **98.35 %** | **98.56 %** |

So the check per PDF is: records, minus `not_voter_box`, minus repair entries, minus code `Q` = cover total. Codes `#`,
`E` and `S` count as electors. The parts that differ (1-6 records) are the review list for missing or extra boxes.

## How to look at the data yourself

```bash
set -a; . ~/.config/s1d/eci-rolls.env; set +a          # read key of the eci-rolls bucket
aws s3 cp s3://eci-rolls/eci-rolls-all-ocr/ocr/S25/BEN/1/1.summary.json -   # one part's summary
psql -d scrape_hub -c "select record_id, data->'pdfs'->0->>'flag_rate' from records
  where project = 'eci-rolls-all-ocr' and record_id like 'S25/BEN/1/%' limit 5"
```
