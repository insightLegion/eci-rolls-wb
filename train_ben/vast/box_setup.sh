#!/bin/bash
# Set up a fresh Vast box (image pytorch/pytorch, CUDA 12.x) for train_ben. Run as root on the box; launch.py does it.
#   /root/code.tgz     git archive of the branch: train_ben/ + the lbR5 models (launch.py; no GitHub token on the box)
#   data: /root/data.tar copied by scp, or DATA_URL=<presigned URL> in the environment of this call (not stored)
# Result: code in /root/eci, data extracted into /root/data, torch sees the GPU. Idempotent. Log: /root/setup.log
set -euo pipefail
exec > >(tee -a /root/setup.log) 2>&1
export DEBIAN_FRONTEND=noninteractive
for c in tmux rsync curl; do command -v $c >/dev/null || NEED=1; done
[ -z "${NEED:-}" ] || { apt-get update -q && apt-get install -y -q --no-install-recommends tmux rsync curl ca-certificates; }
mkdir -p /root/eci && tar -xzf /root/code.tgz -C /root/eci && echo "${COMMIT:-?}" > /root/eci/COMMIT
echo "code $(cat /root/eci/COMMIT)"
# the image's torch stays; only what train_ben needs on top of it
python -m pip install -q --root-user-action=ignore opencv-python-headless rapidfuzz onnx onnxruntime
mkdir -p /root/data /root/out
if [ -n "${DATA_URL:-}" ] && [ ! -f /root/data/.done ]; then curl -fsSL --retry 3 "$DATA_URL" -o /root/data.tar; fi
if [ -f /root/data.tar ]; then tar -xf /root/data.tar -C /root/data && rm -f /root/data.tar && touch /root/data/.done; fi
echo "data: $(find /root/data -name labels.jsonl | wc -l) labels.jsonl, $(du -sh /root/data | cut -f1)"
python -c "import torch, cv2; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-', 'cpus', __import__('os').cpu_count())"
