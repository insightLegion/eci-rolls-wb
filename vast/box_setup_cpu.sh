#!/bin/bash
# Set up one Vast box for eci-rolls OCR on its CPUs only (kl-final, 2026-12-01): no GPU server, onnxruntime CPU from
# requirements.txt, as on the GitHub runners (Ubuntu 24.04 apt Tesseract 5.3.4 + the item languages' traineddata).
# Run as root after /root/eci-git.tgz is copied. Idempotent. Log: /root/setup.log. LANGS (default "eng mal"): apt traineddata.
set -euo pipefail
exec > >(tee -a /root/setup.log) 2>&1
export DEBIAN_FRONTEND=noninteractive
. /etc/os-release
[ "$VERSION_ID" = 24.04 ] || { echo "need Ubuntu 24.04 (Tesseract 5.3.4 as on the runners), got $VERSION_ID"; exit 1; }
PK=""; for l in ${LANGS:-eng mal}; do PK="$PK tesseract-ocr-$l"; done
if ! command -v tesseract >/dev/null || ! dpkg -s $PK >/dev/null 2>&1; then
  apt-get update -q
  apt-get install -y -q --no-install-recommends tesseract-ocr $PK python3 python3-venv python3-pip git ca-certificates nscd
fi
pgrep -x nscd >/dev/null || nscd     # DNS cache for hundreds of workers (see box_setup.sh)
git config --global --get-all safe.directory | grep -qx /app || git config --global --add safe.directory /app
if [ ! -f /app/requirements.txt ]; then
  mkdir -p /app && tar -xzf /root/eci-git.tgz -C /app && git -C /app checkout -q -f HEAD
fi
if [ ! -x /venv/bin/python ]; then
  python3 -m venv /venv
  /venv/bin/pip install -q -r /app/requirements.txt 'scrape-hub-client @ git+https://github.com/s1d-labs/runner@sdk-stable#subdirectory=sdk'
fi
/venv/bin/python -c "import onnxruntime as o, pymupdf, numpy; print('ort', o.__version__, 'pymupdf', pymupdf.__version__, 'numpy', numpy.__version__)"
echo "setup done: $(nproc) CPUs, commit $(git -C /app rev-parse --short HEAD), $(tesseract --version 2>&1 | head -1)"
