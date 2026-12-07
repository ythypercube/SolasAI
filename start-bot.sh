#!/usr/bin/env bash
# Starts the SolasAI Minecraft bot service on this PC and opens its control page.
# Configure the backend in ai/clients/minecraft-bot-service/.env (see .env.example)
# or pass MC_AGENT_URL=<other-url>/mc-agent ./start-bot.sh
set -euo pipefail

DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/ai/clients/minecraft-bot-service"
cd "$DIR"

command -v node >/dev/null || { echo "Node.js 20+ is required: https://nodejs.org" >&2; exit 1; }

if [[ -f .env ]]; then
  set -a; source .env; set +a
fi

[[ -d node_modules ]] || npm install --no-audit --no-fund

PORT="${BOT_SERVICE_PORT:-8789}"
URL="http://127.0.0.1:${PORT}"
echo "SolasAI bot service: $URL"
echo "Backend (/mc-agent): ${MC_AGENT_URL:-https://solasai-nine.vercel.app/mc-agent (default; override with MC_AGENT_URL)}"
echo "Press Ctrl+C to stop."

# Open the control page once the service answers.
(
  for _ in $(seq 1 40); do
    if curl -fs "$URL/health" >/dev/null 2>&1; then
      xdg-open "$URL" >/dev/null 2>&1 || open "$URL" >/dev/null 2>&1 || true
      break
    fi
    sleep 0.5
  done
) &

exec node index.js
