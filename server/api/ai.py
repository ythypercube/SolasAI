"""Vercel Python function serving the SolasAI model.

Routes (all under /api/ai, see the rewrites in vercel.json):
  GET  /health      model status
  POST /chat        {"sessionId", "message", "history"?}  ->  {"ok", "reply", "sessionId"}
  POST /chat-plain  same body, plain-text reply
  POST /reset       {"sessionId"}
  POST /feedback    {"sessionId", "message", "reply", "rating", "improvement"?}

The route is read from the `action` query parameter (set by the rewrite) or, failing
that, from the last segment of the request path.
"""

import json
import os
import sys
from http.server import BaseHTTPRequestHandler
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from solasai import Engine  # noqa: E402

MAX_MESSAGE_LENGTH = int(os.getenv('MAX_MESSAGE_LENGTH', '7000'))
MAX_SESSION_ID_LENGTH = int(os.getenv('MAX_SESSION_ID_LENGTH', '128'))
MAX_BODY_BYTES = 1_000_000

engine = Engine()

Response = tuple[int, str, bytes]


def _json(status: int, payload: dict) -> Response:
    return status, 'application/json', json.dumps(payload).encode()


def _text(status: int, text: str) -> Response:
    return status, 'text/plain; charset=utf-8', text.encode()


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


def dispatch(method: str, action: str, data: dict) -> Response:
    if action == 'health' and method == 'GET':
        config = engine.model.config
        return _json(200, {
            'ok': True,
            'model': 'solasgpt',
            'layers': config['num_layers'],
            'embedDim': config['embed_dim'],
            'blockSize': config['block_size'],
            'knowledgePairs': len(engine.knowledge.pairs),
        })

    if method != 'POST' or action not in {'chat', 'chat-plain', 'reset', 'feedback'}:
        return _json(404, {'ok': False, 'error': 'not found'})

    if action in {'chat', 'chat-plain'}:
        session_id, message, error = _validate(data)
        if error:
            return _text(400, f'ERROR: {error}') if action == 'chat-plain' else _json(400, {'ok': False, 'error': error})
        reply = engine.chat(session_id, message, _history(data))
        if action == 'chat-plain':
            return _text(200, reply)
        return _json(200, {'ok': True, 'reply': reply, 'sessionId': session_id})

    session_id = _session_id(data)
    if action == 'reset':
        engine.reset(session_id)
        return _json(200, {'ok': True, 'sessionId': session_id})

    rating = str(data.get('rating', '')).strip()
    if not rating:
        return _json(400, {'ok': False, 'error': 'rating is required'})
    result = engine.feedback(
        session_id,
        str(data.get('message', '')).strip(),
        str(data.get('reply', '')).strip(),
        rating,
        str(data.get('improvement', '')).strip(),
    )
    return _json(200, {'ok': True, 'sessionId': session_id, **result})


class handler(BaseHTTPRequestHandler):
    """Entry point Vercel invokes for every request to /api/ai/*."""

    def _handle(self, method: str) -> None:
        parsed = urlparse(self.path)
        action = parse_qs(parsed.query).get('action', [''])[0] or parsed.path.rstrip('/').rsplit('/', 1)[-1]

        data: dict = {}
        if method == 'POST':
            length = int(self.headers.get('Content-Length') or 0)
            if length > MAX_BODY_BYTES:
                status, content_type, body = _json(413, {'ok': False, 'error': 'request body too large'})
                return self._send(status, content_type, body)
            try:
                parsed_body = json.loads(self.rfile.read(length) or b'{}')
                data = parsed_body if isinstance(parsed_body, dict) else {}
            except ValueError:
                data = {}

        self._send(*dispatch(method, action, data))

    def _send(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._handle('GET')

    def do_POST(self):
        self._handle('POST')
