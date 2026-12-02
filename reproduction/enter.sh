#!/usr/bin/env bash
set -euo pipefail
if [ "$(docker inspect -f '{{.State.Running}}' quarot-run)" != true ]; then
  docker start quarot-run >/dev/null
fi
exec docker exec -it -w /workspace/QuaRot quarot-run bash
