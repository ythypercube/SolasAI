# SolasAI

SolasAI is a small character-level GPT (**SolasGPT**) plus a retrieval knowledge base, wrapped in a chat engine that answers TurboWarp, Minecraft and general questions. It uses only its own model: there is no OpenAI, Ollama or other third-party model endpoint.

```
ai/       the AI: model, datasets, training, export, clients (TurboWarp, Minecraft bot, Fabric mod)
server/   what you deploy to Vercel: model API (Python) + TurboWarp/Minecraft backend (Node)
```

## How it fits together

```
TurboWarp / Minecraft clients ──► Vercel (server/)
                                   ├─ api/index.js  Node: /chat, /chat-plain, /reset, /feedback, /mc-agent, ...
                                   └─ api/ai.py     Python: /api/ai/*  (SolasGPT in NumPy + knowledge retrieval)
```

* `ai/` is the source of truth for the model and data. `python ai/export.py` turns the PyTorch checkpoint and the datasets into `server/solasai/data/` (`weights.npz`, `vocab.json`, `knowledge.jsonl.gz`), which is all the server needs. PyTorch is only used for training/exporting, so the deployment stays small.
* The chat engine answers in this order: rules (greetings, arithmetic, unit facts) → knowledge-base match → SolasGPT generation → safe fallback.

## Deploy to Vercel

1. Import the repo in Vercel and set **Root Directory** to `server`. `vercel.json` sets the framework to "Other" (plain functions), so leave the preset alone; if Vercel auto-picked Flask/Express, switch it to Other in Settings → Build & Development.
2. Optionally set environment variables from [server/.env.example](server/.env.example) (rate limits, `API_KEYS`, ...).
3. Deploy. The Python model API is at `https://solasai-nine.vercel.app/api/ai/*`; everything else goes to the Node backend. Nothing needs to run on localhost.

If *Deployment Protection* is on, enable "Protection Bypass for Automation" so the Node function can call the Python function (the secret is picked up automatically as `VERCEL_AUTOMATION_BYPASS_SECRET`).

Run the whole deployment locally with the Vercel CLI: `cd server && npm install && npx vercel dev` (serves on `:3000`; requires `vercel login`).

### Endpoints

| Route | Description |
| --- | --- |
| `POST /chat`, `POST /chat-plain` | Chat (JSON / plain text). Body: `{"sessionId","message"}` |
| `POST /reset`, `POST /feedback` | Clear a session / rate a reply |
| `POST /mc-agent`, `POST /mc-feedback` | Minecraft agent decisions and feedback |
| `GET /health` | Backend status |
| `GET/POST /api/ai/{health,chat,chat-plain,reset,feedback}` | Direct model API. `chat` also accepts `"history": ["User: ...", "Assistant: ..."]` because serverless instances do not keep sessions |

Session memory lives in the function instance, so it can reset between requests on Vercel; send `history` to the model API if you need continuity.

## Working on the AI

```bash
pip install -r ai/requirements.txt
python ai/training/train.py --dataset all     # train → ai/models/model_checkpoint.pt
python ai/export.py                           # refresh server/solasai/data/
python ai/chat.py                             # talk to it in the terminal
python ai/training/evaluate_qa.py             # QA regression cases
python ai/datasets/dedupe.py                  # drop repeated pairs after editing/expanding datasets
```

Datasets (`ai/datasets/`) are `[CHAT]` / `[CODE]` / `[MINECRAFT]` tagged `User:` / `Assistant:` line pairs in `conversation/`, `coding/` and `minecraft/`. Every `.txt` file there is used for training and for the retrieval knowledge base. `feedback_log.jsonl` collects replies flagged for improvement; `ai/training/build_feedback_dataset.py` turns them into new training pairs.

## Tests

```bash
cd server && npm install && npm test            # Node wiring + Python engine/API tests (Python side only needs numpy)
python -m unittest discover -s ai/tests         # NumPy runtime vs. PyTorch checkpoint (needs torch)
```

## Clients (`ai/clients/`)

* `minecraft-bot-service/` – mineflayer bot that plays Minecraft using `/mc-agent`. Runs on your own PC: `./start-bot.sh` starts it and opens the control page at `http://127.0.0.1:8789` (not Vercel-compatible, see its README).
* `fabric-mc-ai-agent/` – Fabric mod that sends game state to `/mc-agent`.
* `litematic-build-service/` – helper service for Litematica schematics (used by the redstone/build endpoints; set `LITEMATIC_BUILD_SERVICE_URL`).
* `turbowarp/` – the `SolasGPT.sb3` TurboWarp project, its generator, and the optional robot bridge. The `.sb3` talks to `http://localhost:8797` (chat) and `:8900` (robot); `run_robot_stack.sh` starts those locally against your deployed model API. To point a freshly built project at Vercel instead:
  `SOLAS_BACKEND_URL=https://solasai-nine.vercel.app/chat-plain SOLAS_FEEDBACK_URL=https://solasai-nine.vercel.app/feedback SOLAS_SB3_OUT=SolasGPT.sb3 python build_sb3.py`
