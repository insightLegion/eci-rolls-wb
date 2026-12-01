#!/bin/bash
# Set up one Vast GPU box for eci-rolls OCR (2026-11-28). Run as root on the box after /root/eci-git.tgz is copied there.
# Same OS and Tesseract as the runners (Ubuntu 24.04 apt: tesseract 5.3.4), the family commit from the bundle, the production
# requirements with onnxruntime-gpu 1.32.0 (CUDA 13 wheels) in place of onnxruntime 1.32.0. Then one gpu_crnn server per GPU.
# Idempotent. Log: /root/setup.log
set -euo pipefail
exec > >(tee -a /root/setup.log) 2>&1
export DEBIAN_FRONTEND=noninteractive
. /etc/os-release
[ "$VERSION_ID" = 24.04 ] || { echo "need Ubuntu 24.04 (Tesseract 5.3.4 as on the runners), got $VERSION_ID"; exit 1; }
if ! command -v tesseract >/dev/null || ! dpkg -s tesseract-ocr-hin >/dev/null 2>&1; then
  apt-get update -q
  apt-get install -y -q --no-install-recommends tesseract-ocr tesseract-ocr-hin tesseract-ocr-eng python3 python3-venv python3-pip git ca-certificates
fi
# DNS cache: 100-250 workers resolve scrape.s1d.me and the bucket hosts for every request (a 3080x8 host lost DNS on
# 28 Nov after the workers started); nscd caches the answers in the box (no systemd in the container: run it directly)
command -v nscd >/dev/null || apt-get install -y -q --no-install-recommends nscd
pgrep -x nscd >/dev/null || nscd
git config --global --get-all safe.directory | grep -qx /app || git config --global --add safe.directory /app
if [ ! -f /app/requirements.txt ]; then
  mkdir -p /app && tar -xzf /root/eci-git.tgz -C /app && git -C /app checkout -q -f HEAD
fi
if [ ! -x /venv/bin/python ]; then
  python3 -m venv /venv
  grep -v '^onnxruntime' /app/requirements.txt > /root/req.txt
  /venv/bin/pip install -q -r /root/req.txt onnx==1.23.2 "onnxruntime-gpu[cuda,cudnn]==1.32.0" numpy==2.3.5 \
    'scrape-hub-client @ git+https://github.com/s1d-labs/runner@sdk-stable#subdirectory=sdk'
fi
# pymupdf 2.x depends on the CPU package onnxruntime, whose files overwrite onnxruntime-gpu's (no CUDA provider then):
# keep only onnxruntime-gpu (same version; pymupdf's layout feature that wants onnxruntime is not used)
if /venv/bin/pip show onnxruntime >/dev/null 2>&1; then
  /venv/bin/pip uninstall -q -y onnxruntime onnxruntime-gpu
  /venv/bin/pip install -q --no-deps "onnxruntime-gpu==1.32.0"
fi
/venv/bin/python -c "import onnxruntime as o, numpy; print('ort', o.__version__, o.get_available_providers(), 'numpy', numpy.__version__)"
if [ "${ECI_GPU_TRT:-0}" = 1 ] && ! /venv/bin/pip show tensorrt-cu13 >/dev/null 2>&1; then
  /venv/bin/pip install -q "tensorrt-cu13==10.16.1.11"     # onnxruntime-gpu 1.32 links libnvinfer.so.10
fi
export LD_LIBRARY_PATH=/venv/lib/python3.12/site-packages/tensorrt_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
NG=$(nvidia-smi -L | wc -l)
mkdir -p /run/eci
NP=${ECI_GPU_PROCS:-1}      # server processes per GPU (one Python process per GPU queued requests behind its GIL: 40 ms per run)
GPUS=${ECI_GPU_LIST:-$(seq -s, 0 $((NG - 1)))}   # e.g. ECI_GPU_LIST=1,2,3 when a GPU of the host is broken (busy/unavailable)
for g in ${GPUS//,/ }; do
  for k in $(seq 0 $((NP - 1))); do
    sock=/run/eci/gpu${g}_$k.sock
    if ! pgrep -f "gpu_crnn.py serve --sock $sock" >/dev/null; then
      nohup /venv/bin/python /app/eciocr/prod/gpu_crnn.py serve --sock $sock --device $g --streams "${ECI_GPU_STREAMS:-2}" \
        --precision "${ECI_GPU_PRECISION:-qdq}" --tf32 "${ECI_GPU_TF32:-0}" --trt "${ECI_GPU_TRT:-0}" --procs "$NP" \
        > /root/gpu${g}_$k.log 2>&1 &
    fi
  done
done
sleep 2
echo "setup done: $NG GPU(s), $(nproc) CPUs, commit $(git -C /app rev-parse --short HEAD)"
