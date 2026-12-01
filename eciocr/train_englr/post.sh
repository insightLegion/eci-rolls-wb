#!/bin/bash
# post.sh RUN SHORT Q : /vol/out/RUN (fp32 onnx) -> int8 (job4 quant.py, calib = job4 calib 600 eng_2027 crops, --exclude-first Q)
# -> /root/models/SHORT_qQ (+ arch.json, charset.json); the K11 models are linked there too.
set -euo pipefail
R=$1; SH=$2; Q=$3; M=/root/models; mkdir -p $M
for k in j4r2b_sa_q0 j4r1_g2_q0 j4r3_dbS_q2 j4r3_d3S_q2; do [ -e $M/$k ] || ln -s /root/kit/repo/models/$k $M/$k; done
/root/venv/bin/python /root/kit/quant.py /vol/out/$R $M/${SH}_q$Q --calib /root/kit/calib --exclude-first $Q > $M/quant_${SH}.log 2>&1
cp /vol/out/$R/arch.json /vol/out/$R/charset.json $M/${SH}_q$Q/
echo "$R -> ${SH}_q$Q $(du -k $M/${SH}_q$Q/crnn.onnx | cut -f1) KB"
