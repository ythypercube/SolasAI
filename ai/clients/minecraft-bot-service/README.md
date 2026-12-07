# Minecraft Bot Service

A mineflayer bot that joins a Minecraft server and follows an objective, asking the SolasAI server's `/mc-agent` endpoint what to do each tick. It keeps a long-lived connection, so run it on your own machine or an always-on host (it cannot run on Vercel).

## Run

From the repo root:

```bash
cp ai/clients/minecraft-bot-service/.env.example ai/clients/minecraft-bot-service/.env   # optional, only to change settings
./start-bot.sh
```

This installs dependencies on first run, starts the service on `http://127.0.0.1:8789` and opens the control page in your browser. You can also set the backend URL on that page. Without a `.env`, pass it inline: `MC_AGENT_URL=https://<project>.vercel.app/mc-agent ./start-bot.sh`.

## Configuration (environment)

| Variable | Default | Meaning |
| --- | --- | --- |
| `MC_AGENT_URL` | `https://solasai-nine.vercel.app/mc-agent` | SolasAI server `/mc-agent` URL (chat replies use the same host's `/chat`) |
| `BOT_SERVICE_PORT` | `8789` | Port of this service |
| `DEFAULT_BOT_USERNAME` | `SolasAIBot` | Bot name |
| `DEFAULT_BOT_AUTH` | `offline` | `offline` or `microsoft` |
| `USERNAME_CACHE_DIR` | system temp dir | Where reconnect identities are stored |

## API

* `POST /start` – `{"host","port","username","auth","objective","backendUrl"}`
* `POST /objective` – `{"objective":"collect wood and craft"}`
* `POST /stop` – disconnect the bot
* `GET /status`, `GET /health`, `GET|POST /backend`, `GET /bases`
* `POST /voice/speak`, `POST /voice/listen` – optional voice helpers (use `../turbowarp/solasai_speak.py`)

Players can talk to the bot in game by starting a chat message with `solasai`.

For premium servers use valid credentials and a supported auth flow.
