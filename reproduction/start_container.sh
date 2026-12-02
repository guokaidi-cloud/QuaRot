#!/usr/bin/env bash
set -euo pipefail
if docker inspect quarot-run >/dev/null 2>&1; then
  docker start quarot-run >/dev/null
else
  docker run -d --name quarot-run --gpus all --ipc=host \
    --user 1000:1000 --entrypoint /bin/bash \
    -v /home/synapx/work/kaidiguo/QuaRot:/workspace/QuaRot \
    -v /home/synapx/.cache/huggingface:/home/quarot/.cache/huggingface \
    -v /home/synapx/.local/bin/uv:/usr/local/bin/uv:ro \
    -w /workspace/QuaRot quarot:torch2.2.1-cu121 -c 'sleep infinity'
fi
