# eci-rolls docs for beginners

These pages explain the `eci-rolls` family: what it does, how the parts connect, where West Bengal (S25) stands, and what
can come next. Read them in this order:

1. [01-overview.md](01-overview.md): what the repo does, and why it is not like other families. Words you must know.
2. [02-pipeline.md](02-pipeline.md): projects, tasks, queue keys, bucket paths, planners. From a PDF to a Parquet file.
3. [03-ocr-engine.md](03-ocr-engine.md): how one voter box becomes one record. CRNNs, Tesseract, flags, model sets, scores.
4. [04-gpu-and-training.md](04-gpu-and-training.md): rented GPU boxes, the gold gate, and how the models were trained.
5. [05-west-bengal.md](05-west-bengal.md): the current state of the Bengali rolls (S25), with numbers and open problems.
6. [06-future-scope.md](06-future-scope.md): work that can come next, in order of value.

`GPU_RESULT.md` is the owner's own measurement note for the GPU path (28 Nov 2026). It is not a beginner page.

## Quick facts (1 Dec 2026)

- Family owner: Sarthak. Repo: `s1d-labs/eci-rolls` (public). Forks are turned off.
- Bucket: `eci-rolls` (Backblaze B2, `us-east-005`). Members get a read key from the owner.
- About 500 files in git, 459 MB of models in `models/`. Most training data and the gold sets are not in git.
- Production OCR runs on rented Vast GPU boxes, not on the GitHub runners of the pool.

## Credit

These docs were written by Trideep Sasmal ([InsightLegion](https://github.com/insightLegion)) on 1 Dec 2026, from the
code at commit `2ac0889`, the hub records and the bucket. The engine, the models and the measurements are the owner's work.
