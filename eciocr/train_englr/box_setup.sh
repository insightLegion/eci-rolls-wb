#!/bin/bash
# eng-lowres: set up the Vast box (Ubuntu 24.04 = runners' Tesseract 5.3.4): OCR (production pins) + torch for training.
set -euo pipefail
exec > >(tee -a /root/setup.log) 2>&1
export DEBIAN_FRONTEND=noninteractive
command -v tesseract >/dev/null || { apt-get update -q; apt-get install -y -q --no-install-recommends tesseract-ocr tesseract-ocr-eng python3 python3-venv python3-pip ca-certificates zstd; }
if [ ! -x /root/venv/bin/python ]; then
  python3 -m venv /root/venv
  /root/venv/bin/pip install -q -r /root/kit/repo/requirements.txt onnx onnxscript sympy pillow
  /root/venv/bin/pip install -q torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
  /root/venv/bin/pip install -q "opencv-python-headless==4.10.0.84"
fi
/root/venv/bin/python -c "import torch, onnxruntime, cv2, numpy, pymupdf; print('torch', torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), 'ort', onnxruntime.__version__, 'cv2', cv2.__version__, 'np', numpy.__version__, 'pymupdf', pymupdf.__version__)"
tesseract --version 2>&1 | head -1; dpkg-query -W -f '${Version}\n' tesseract-ocr-eng
echo "setup done"
