"""Vercel Python function serving the SolasAI model.

Routes (all under /api/ai):
  GET  /health      model status
  POST /chat        {"sessionId", "message", "history"?}  ->  {"ok", "reply", "sessionId"}
  POST /chat-plain  same body, plain-text reply
  POST /reset       {"sessionId"}
  POST /feedback    {"sessionId", "message", "reply", "rating", "improvement"?}
"""

import os
import sys

from flask import Flask, jsonify, request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from solasai import Engine  # noqa: E402

MAX_MESSAGE_LENGTH = int(os.getenv('MAX_MESSAGE_LENGTH', '7000'))
MAX_SESSION_ID_LENGTH = int(os.getenv('MAX_SESSION_ID_LENGTH', '128'))

app = Flask(__name__)
engine = Engine()


def _body() -> dict:
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else {}


def _session_id(data: dict) -> str:
    return str(data.get('sessionId', 'default')).strip() or 'default'


def _history(data: dict) -> list[str] | None:
    history = data.get('history')
    if not isinstance(history, list):
        return None
    return [line for line in history if isinstance(line, str)][-16:]


def _validate(data: dict) -> tuple[str, str, str | None]:
    """Return (session_id, message, error)."""
    session_id, message = _session_id(data), str(data.get('message', '')).strip()
    if len(session_id) > MAX_SESSION_ID_LENGTH:
        return session_id, message, f'sessionId must be at most {MAX_SESSION_ID_LENGTH} characters'
    if not message:
        return session_id, message, 'message is required'
    if len(message) > MAX_MESSAGE_LENGTH:
        return session_id, message, f'message must be at most {MAX_MESSAGE_LENGTH} characters'
    return session_id, message, None


@app.get('/api/ai/health')
def health():
    config = engine.model.config
    return jsonify({
        'ok': True,
        'model': 'solasgpt',
        'layers': config['num_layers'],
        'embedDim': config['embed_dim'],
        'blockSize': config['block_size'],
        'knowledgePairs': len(engine.knowledge.pairs),
    })


@app.post('/api/ai/chat')
def chat():
    data = _body()
    session_id, message, error = _validate(data)
    if error:
        return jsonify({'ok': False, 'error': error}), 400
    reply = engine.chat(session_id, message, _history(data))
    return jsonify({'ok': True, 'reply': reply, 'sessionId': session_id})


@app.post('/api/ai/chat-plain')
def chat_plain():
    data = _body()
    session_id, message, error = _validate(data)
    if error:
        return f'ERROR: {error}', 400, {'Content-Type': 'text/plain; charset=utf-8'}
    reply = engine.chat(session_id, message, _history(data))
    return reply, 200, {'Content-Type': 'text/plain; charset=utf-8'}


@app.post('/api/ai/reset')
def reset():
    session_id = _session_id(_body())
    engine.reset(session_id)
    return jsonify({'ok': True, 'sessionId': session_id})


@app.post('/api/ai/feedback')
def feedback():
    data = _body()
    rating = str(data.get('rating', '')).strip()
    if not rating:
        return jsonify({'ok': False, 'error': 'rating is required'}), 400
    session_id = _session_id(data)
    result = engine.feedback(
        session_id,
        str(data.get('message', '')).strip(),
        str(data.get('reply', '')).strip(),
        rating,
        str(data.get('improvement', '')).strip(),
    )
    return jsonify({'ok': True, 'sessionId': session_id, **result})
