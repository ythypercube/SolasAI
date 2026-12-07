#!/usr/bin/env bash
# Local helpers for SolasGPT.sb3, which talks to http://localhost:8797 (chat) and
# http://localhost:8900 (robot bridge).
#
#   SOLASGPT_URL=https://your-project.vercel.app/api/ai ./run_robot_stack.sh
#
# The chat backend on :8797 is server/src/app.js; the model itself runs on Vercel.
set -euo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SERVER_DIR="$HERE/../../../server"

: "${SOLASGPT_URL:?Set SOLASGPT_URL to your deployment's model API, e.g. https://your-project.vercel.app/api/ai}"
export SOLASGPT_URL

PIDS=()
trap 'kill "${PIDS[@]}" 2>/dev/null || true' EXIT INT TERM

(cd "$SERVER_DIR" && PORT=8797 node src/app.js) &
PIDS+=($!)
python3 "$HERE/robot_bridge.py" &
PIDS+=($!)

echo "Chat backend: http://127.0.0.1:8797   Robot bridge: http://127.0.0.1:${ROBOT_BRIDGE_PORT:-8900}"
echo "Press Ctrl+C to stop."
wait -n
