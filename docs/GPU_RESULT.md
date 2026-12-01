# j5r4 on GPU: result (28 Nov 2026)

Code: s1d-labs/eci-rolls branch `gpu` (eciocr/prod/gpu_crnn.py, vast/). The GitHub runners are banned; OCR now runs on rented
Vast boxes (owner: "build the GPU version", spend limit US$22).

## What runs where
- One `gpu_crnn.py` server process per GPU (4 per GPU in production) holds every CRNN of the set. The OCR processes (CPU: PDF
  page, boxes, lines, Tesseract, rules) send their crop batches over a Unix socket and get argmax + confidence back.
- The batches are the CPU path's batches (same crops, same order, same padding). The server only splits a batch along N.
- Graph used in production (`--precision f32 --trt 1`): the j5r4 int8 file with (1) weight DequantizeLinear folded into float
  weights (the same values), (2) every activation QuantizeLinear->DequantizeLinear pair replaced by a Clip to the same range
  (the saturation stays, the rounding to the int8 grid goes), then a TensorRT fp16 engine (cached per GPU type).
  Removing the pairs without the Clip gave garbage (0 % of crops equal): the models rely on the saturation.
- Every row names it: `ocr_tools.crnn_device` = `cuda:<GPU>:tensorrt-fp16/clip-graph`; `ocr_code` = the commit.

## Accuracy: gold sets (job5 gold v1.1 + GEMP, 1,577 records on the gold pages; score_j5.py)
Record % / unflagged % / flag % / silent errors. "box CPU" = the same box, CPU path (int8, ORT CPU).

| Set (boxes) | 25 Nov Modal CPU | box CPU int8 | GPU int8 (CUDA, QDQ graph) | GPU TensorRT fp16 (production) |
|---|---|---|---|---|
| GE (284) | 98.59 / 100 / 23.24 / 0 | 98.59 / 100 / 23.24 / 0 | 98.59 / 100 / 22.89 / 0 | 98.59 / 100 / 23.24 / 0 |
| BSIR (285) | 99.65 / 99.56 / 20.70 / 1 | 99.65 / 99.56 / 20.70 / 1 | 99.30 / 99.56 / 20.35 / 1 | 99.30 / 99.56 / 20.35 / 1 |
| SSRDR (300) | 98.67 / 100 / 18.67 / 0 | 98.67 / 100 / 18.67 / 0 | 98.67 / 100 / 18.33 / 0 | 98.67 / 100 / 18.33 / 0 |
| SSRFIR (276) | 98.55 / 100 / 21.38 / 0 | 98.55 / 100 / 21.74 / 0 | 98.55 / 100 / 21.01 / 0 | 98.55 / 100 / 21.01 / 0 |
| SUP (138, not planned) | 95.65 / 100 / 21.74 / 0 | 96.38 / 100 / 21.74 / 0 | 94.93 / 100 / 21.74 / 0 | 94.93 / 100 / 21.74 / 0 |
| GEMP (294) | 99.66 / 100 / 17.35 / 0 | 99.66 / 100 / 17.35 / 0 | 99.66 / 100 / 17.01 / 0 | 99.66 / 100 / 16.67 / 0 |

- Unflagged accuracy and silent errors: the same on every set. 2 records of 1,577 changed from right to wrong (BSIR 1, SUP 1),
  both in fields that stay flagged. Noise reference: CPU ISA alone (Modal vs box CPU) moved 1 SUP record.
- Record diff box CPU vs TensorRT fp16: 4 values (relation_name 2, name 1, house_no 1), all in flagged fields; 11 flag sets.
- Crop level (744 real crops, one SSR draft page, ORT CPU): clip graph vs int8 graph text equal 99.60 %; folded weights vs
  DequantizeLinear nodes 100 %.
- Plumbing: server path with the CPU provider vs the CPU path: records identical except the timing field t_box_s.

## Speed (one box: RTX 4090 + AMD EPYC 7532, cgroup quota 61.4 CPUs, US$0.517/h; 54 gold PDFs x 4 = 4,588 voter pages, full)
| Mode | pages/s | US$ per million pages |
|---|---|---|
| CPU only (production code) | 3.43 | 41.9 |
| GPU int8 QDQ graph, CUDA EP, 1 server | 8.06 | 17.8 |
| GPU TensorRT fp16 clip graph, 1 server | 13.34 | 10.8 |
| GPU TensorRT fp16 clip graph, 4 servers per GPU | 15.25 | 9.4 |
| same, hub production (Delhi GE 2025, 11:33-11:45) | 15.51 | 9.3 |

GPU model throughput (one model, 4 threads, production-like shapes N 20-64, W 60-700): CUDA EP int8 QDQ 7,550 crops/s; CUDA EP
clip graph f32 ~7,600; TensorRT fp32 2,785; TensorRT fp16 20,396.

## Where the CPU goes now (cProfile, client side, 4 gold pages)
- dev-vps-3: 1.43 CPU-s per page; on the box under load: 3.44 (every function ~2.4x slower: Zen2 2.4 GHz, 2 processes per core).
- Tesseract (libtesseract C API) 63-65 %; our GPU client code 6 %; parsing / rules the rest. GPU servers: ~5.4 cores of 58.
- Tesseract cannot be skipped on name lines without changing flags: with no 2027 roll a name is unflagged only when all 5
  readers agree or Tesseract differs by noise only (NOHINT_TESSCLEAN). `tessedit_do_invert=0`: output identical, no time saved.
- So on a GPU box the CPU (Tesseract) is the limit: choose boxes by fast CPU cores per dollar, with enough GPU.

## Things that went wrong on the way (all fixed)
pymupdf 2.x pulls the CPU package onnxruntime, which overwrites onnxruntime-gpu (no CUDA provider); 28 uncapped GPU sessions ran
the 24 GB card out of memory; 64 crops x 800 px needed > 1.3 GB per run (split along N); TensorRT 11 from pip, ORT 1.32 needs 10;
TensorRT rejects uint8 zero points and weight DequantizeLinear (hence the clip graph with folded weights); ORT thread pools in
the server spun on 10-18 cores (intra_op 1, no spinning); one Python server per GPU queued requests (40 ms per run: 4 servers).

## Other GPU types (gold check before any real work)
- RTX 5060 Ti (Blackwell, 16 GB; box 62978197, EPYC 7B13): gold scores identical to the RTX 4090 TensorRT run on all 6 sets.
  16 GB holds 2 server processes per GPU (each ~4.2 GB with 7 models x 2 TensorRT sessions); 4 per GPU failed (CUBLAS
  allocation). GPU 0 of that host was broken (100 % busy, "CUDA-capable device busy or unavailable"): ECI_GPU_LIST=1,2,3.
- Hosts seen: Japan 3090x4 (direct ssh port timed out; the bundle copy arrived cut) destroyed; 5080x2 never left "loading"
  in 10 min, destroyed by launch.sh. launch.sh now checks the sha256 of the copied bundles and falls back to the Vast proxy.
- RTX 3080 (Ampere, 10 GB, 2 servers per GPU; box 62982899, 8 GPUs, EPYC 7B13) and RTX A4000 (16 GB; box 62982906): gold
  output byte-identical to the RTX 4090 TensorRT output (1,577 records: 0 value, 0 flag differences); RTX 5060 Ti the same.
  So the TensorRT fp16 output does not depend on the GPU type tested (Ampere, Ada, Blackwell).
- Gate (vast/gold_gate.py, in launch.sh): a new box takes hub work only when its gold output has no unflagged value that
  differs from the 4090 reference (box CPU int8 vs that reference: 0 unflagged, 4 flagged-value, 11 flag-set differences).

## Production rates on the hub (12:29-12:38, mostly Delhi SSR items: the final roll reuses ~94 % of the draft's readings)
| Box | voter pages/s | CPU-s per page | US$/h | US$ per million voter pages |
|---|---|---|---|---|
| 1x RTX 4090 + EPYC 7532 (Zen2, quota 61) | 26.3 | 2.13 | 0.517 | 5.45 |
| 3x RTX 5060 Ti (GPU 0 broken) + EPYC 7B13 (Zen3) | 47.0 | 1.43 | 0.625 | 3.69 (GPU-bound: 99-100 %) |

## Experiments after production start (4090 box paused, idle GPU)
1. TensorRT builder optimization level (j5r2_s3x0, 4 threads, production-like shapes, fresh engine caches):
   level 3: 16,568 crops/s, engine build 101.6 s; level 5: 15,820 crops/s (-4.5 %, noise), build 190.9 s. Level 3 stays.
2. Tesseract split on a GPU box client (6 gold pages, dev-vps-3, CPU time): page 1.14 CPU-s, Tesseract 0.99 (87 %):
   name/relation/house/age lines 0.731 (74 % of Tesseract, 60 crops/page), EPIC 0.196, serial/part 0.060, code 0.003.
3. A GPU CRNN in Tesseract's place on the line crops (ECI_LINE5_CRNN=DIR, the 5th voter 'tess'; digits/EPIC/code stay with
   Tesseract). Gold, production types (GE, BSIR, SSRDR, SSRFIR, GEMP; 1,439 records):

   | 5th line reader | correct records | flagged | silent errors (records) | silent fields | gold wall time |
   |---|---|---|---|---|---|
   | Tesseract (production) | 98.96 % | 19.87 % | 1 | relation_name 2 | 16-19 s |
   | c11q | 98.96 % | 15.36 % | 2 | name 2, relation 1, house 1 | 8.5 s |
   | c9q | 98.96 % | 15.08 % | 2 | name 2, house 1 | - |
   | c11g8q | 99.03 % | 9.80 % | 4 | name 2, relation 2, house 1 | 9.9 s |
   | job2_r1_s9mx0 | 99.03 % | 9.10 % | 4 | name 2, relation 2, house 1 | 9.8 s |

   Every CRNN halves the flags and makes the run ~2x faster, but lets 2-4x the silent errors through, mostly names: the
   CRNNs share their training lineage with the j5r2 voters and agree with them on the same wrong name; Tesseract errs
   differently, which is why it catches them. Decision: Tesseract stays as the independent check (switch default off).
   The counts are small (1 vs 2-4 events on 1,439 records): an indicator, but the direction is the same for all four.

## Final configuration (production since 11:52 IST, 28 Nov)
- Model set j5r4 unchanged (rules, voters, Tesseract). CRNNs: gpu_crnn.py `--precision f32 --trt 1` (clip graph, TensorRT fp16,
  builder level 3), 2-4 server processes per GPU by GPU RAM; ocr_tools.crnn_device names GPU and mode.
- Gold: unflagged accuracy and silent errors equal to CPU int8 on all 6 types; output identical across RTX 4090, 5060 Ti,
  3080, A4000; every new box passes vast/gold_gate.py before it takes hub work.
- Cost on the same box (RTX 4090 + 61 CPUs): CPU only US$41.9 per million voter pages -> TensorRT fp16 US$9.4 (4.4x).
  Hub production 28 Nov: 3x 5060 Ti + Zen3 box US$3.7-4.0, 2x A4000 US$3.5, 4090 US$5.5-5.6 per million voter pages.
- The limit is Tesseract (87 % of a GPU box's client CPU); it is the price of the independent check (experiment 3).

## Experiment 4: a new line reader TRAINED on GPU to be independent (Vast RTX 4090, 28 Nov 14:40-15:45 IST)
- Aim: a 5th line reader that can take Tesseract's place without the silent errors of experiment 3.
- Model l5tx1 (vast/train_line5.py; files in models2/gpu/l5tx1): ResNet-style CNN + 4-layer Transformer encoder (6.3 M params),
  from scratch, labels only (no teacher, no init), production input preparation, j5r2 charset. Data: line0-3 of c11.tar,
  ger8_auto.tar, ger8_hard.tar (UP; 574,272 lines after cleaning); 5,292 gold EPICs excluded; the gold states are not in the
  data. 8 epochs, 27 min, ~US$0.4. Validation (held-out UP lines, exact line): 88.9 -> 97.6 -> 98.7 -> 99.2 -> 99.5 -> 99.65
  -> 99.69 -> 99.71 %.
- Export: the traced nn.MultiheadAttention baked the dummy sequence length into a Reshape; an export module with dynamic
  reshapes matches PyTorch to 1.7e-5 at b 1-64, w 8-800. TensorRT failed on this graph (ran on the CUDA EP; ECI_GPU_NOTRT);
  its fp32 feature maps needed ECI_GPU_PIX=4096 within the session memory cap.
- Gold as the 5th line reader (production types, 1,439 records): correct 99.03 %, flagged 9.03 %, silent errors 4 (fields:
  name 2, relation_name 3) - the same as the lineage models of experiment 3 (job2_r1_s9mx0: 99.03 / 9.10 / 4).
- Shared case: GE S04 AC 172 part 25 page 24 box 28, gold name "दहनीं देवी": c11q, job2_r1_s9mx0 and l5tx1 all read
  "दहनी देवी" (anusvara lost) without a flag; with Tesseract the field is flagged. A reader trained on our labels and prints
  learns the same blind spots, whatever its architecture; Tesseract was trained on other data.
- Decision: Tesseract stays as the independent check. Getting rid of it would need a reader trained on DIFFERENT data (not
  available here); a new architecture on the same data does not help (measured).

## Experiment 5: a GPU reader trained to read LIKE Tesseract (Vast RTX 4090 + EPYC 9474F, 28 Nov 15:45-16:20 IST)
- Gold-label fine-tuning was not done: the gold sets are the only clean test; training on them would void every score.
- Targets: Tesseract's own readings of the 574,529 training line crops (vast/tess_label.py: production call, tess_prep,
  hin, psm 7, LSTM; Tesseract 5.3.4 as in production; 194 s on 46 processes; 18 empty readings). Same reader as experiment 4
  (ResNet + Transformer, 48 px), from scratch, charset = Tesseract's characters (>= 20 uses). 8 epochs, 22 min.
  Validation (exact match to Tesseract's string): 82.3 -> 85.3 -> 85.5 -> 87.2 -> 87.3 -> 87.4 -> 87.6 -> 87.6 %.
- Gold box check: the box first reproduced the reference exactly (gate 0 differences), then the run with ECI_LINE5_CRNN.
- Gold, production types: correct 99.03 %, flagged 13.90 %, silent errors 4 (name 2, relation_name 3): the same as
  experiment 4. The shared case "दहनीं देवी" is again read "दहनी देवी" (anusvara lost), unflagged.
- So copying Tesseract's text is not enough: a network on the 48 px input loses the small mark however it is trained.
  Tesseract reads the native crop upscaled 3x. Next test: the same reader at 96 px input.

## Experiment 6: the same Tesseract-target reader at 96 px input (28 Nov 16:20-17:15 IST)
- Why: the learned readers lost the anusvara of "दहनीं" at 48 px; Tesseract reads the native crop upscaled 3x.
- train_line5 --height 96 (one more height halving), Tesseract targets, 5 epochs, 47 min. Validation (exact match to
  Tesseract): 83.5 -> 85.7 -> 87.1 -> 87.7 -> 88.0 % (48 px: 87.6 %). GPU client width cap 800 x H/48 (unchanged at 48 px).
- Gold, production types: correct 98.96 %, flagged 19.67 % (Tesseract 19.87 %), silent errors 3 (Tesseract 1). "दहनीं देवी"
  is now flagged (fixed), but new silent errors appear: SSR draft relation_name 1, SSR final name 1 + relation_name 1.
- How Tesseract protects (fields it flags and the 96 px reader does not, SSR sets): most of its disagreements are noise (an
  anusvara where none is printed: राजकुमारं, गोंकल, बबलीं), but the same sensitivity is right where every learned reader drops
  a mark (सिह -> सिंह, दत -> दत्त). The imitator learns Tesseract's average habit, not that sensitivity.

## Conclusion of experiments 3-6
| 5th line reader | trained on | input | flagged | silent errors |
|---|---|---|---|---|
| Tesseract (production) | its own data | native x3 | 19.87 % | 1 |
| c11q / c9q (j5r2 lineage) | our labels | 48 px | 15.1-15.4 % | 2 |
| c11g8q / job2_r1_s9mx0 | our labels | 48 px | 9.1-9.8 % | 4 |
| l5tx1 (new architecture) | our labels | 48 px | 9.03 % | 4 |
| l5tess (copies Tesseract) | Tesseract's text | 48 px | 13.90 % | 4 |
| l5tess96 (copies Tesseract) | Tesseract's text | 96 px | 19.67 % | 3 |
Every GPU reader made more silent errors than Tesseract (counts are small: 1,439 records; but all five go the same way).
Tesseract stays as the independent check; its CPU cost is the price of it. Models, logs and the 574,529 Tesseract readings
are in models2/gpu (l5tx1, l5tess, l5tess96, tess_targets.jsonl). Training cost about US$1.6 in all.

## Experiment 7: selective Tesseract (28 Nov 17:20-17:45 IST)
- The 96 px GPU reader (l5tess96) reads every line; a line whose reader confidence (lowest character softmax value) is below
  a threshold goes to Tesseract after all (ECI_LINE5_TESS_BELOW). Thresholds fixed beforehand, all reported (not tuned on gold).
  Baseline on the same box first: gold gate 0 differences.

  | threshold | lines to Tesseract | Tesseract stage time | flagged | silent errors |
  |---|---|---|---|---|
  | (production: all lines) | 100 % | 131 s | 19.87 % | 1 |
  | 0.99 / 0.97 / 0.90 | 99.9 / 99.3 / 95.6 % | 142 s | 19.6-19.8 % | 1 |
  | 0.6 | 50.7 % | 102 s | 17.93 % | 2 |
  | 0.4 | 1.7 % | 61 s | 19.46 % | 3 |
  | 0.2 | 0.1 % | 61 s | 19.60 % | 3 |

- The reader's confidence does not mark the risky lines: its unanimous wrong readings are confident ones. Tesseract's safety
  comes back only when ~96 % of lines go to it, which saves nothing. (The 61 s floor is EPIC + serial/part Tesseract.)

## Final answer on the Tesseract question
Six GPU approaches were measured against the gold sets (existing CRNNs, a new architecture on our labels, readers trained on
Tesseract's readings at 48 and 96 px, selective Tesseract). None kept silent errors at Tesseract's level while removing its CPU
cost. The production configuration keeps Tesseract. Removing it safely needs a line reader trained on data independent of ours
(other prints, other labels); none is available here.
