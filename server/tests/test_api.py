import json
import os
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'api'))
os.environ['FEEDBACK_LOG_PATH'] = os.devnull

import ai  # noqa: E402  (server/api/ai.py)


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(('127.0.0.1', 0), ai.handler)
        cls.base = f'http://127.0.0.1:{cls.server.server_address[1]}'
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def request(self, method, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, method=method,
                                     headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req) as res:
                return res.status, res.headers.get_content_type(), res.read().decode()
        except urllib.error.HTTPError as err:
            return err.code, err.headers.get_content_type(), err.read().decode()

    def post_json(self, path, body):
        status, _, text = self.request('POST', path, body)
        return status, json.loads(text)

    def test_health(self):
        status, _, text = self.request('GET', '/api/ai/health')
        self.assertEqual(status, 200)
        self.assertGreater(json.loads(text)['knowledgePairs'], 0)

    def test_chat_by_path(self):
        status, data = self.post_json('/api/ai/chat', {'sessionId': 't', 'message': 'what is 2 + 2'})
        self.assertEqual((status, data['reply']), (200, 'The answer is 4.'))

    def test_chat_by_action_query(self):
        # Vercel rewrites /api/ai/chat to /api/ai?action=chat
        status, data = self.post_json('/api/ai?action=chat', {'message': 'what is 3 + 3'})
        self.assertEqual(data['reply'], 'The answer is 6.')

    def test_chat_plain_returns_text(self):
        status, content_type, text = self.request('POST', '/api/ai/chat-plain', {'message': 'thanks'})
        self.assertEqual((status, content_type, text), (200, 'text/plain', "You're welcome."))

    def test_stateless_history_is_used(self):
        _, data = self.post_json('/api/ai/chat', {
            'message': 'explain more',
            'history': ['User: hi', 'Assistant: Hello there friend.'],
        })
        self.assertIn('Hello there friend.', data['reply'])

    def test_validation_and_unknown_routes(self):
        self.assertEqual(self.post_json('/api/ai/chat', {})[0], 400)
        self.assertEqual(self.request('POST', '/api/ai/chat-plain', {'message': ' '})[0], 400)
        self.assertEqual(self.post_json('/api/ai/feedback', {})[0], 400)
        self.assertEqual(self.request('GET', '/api/ai/nope')[0], 404)

    def test_feedback_and_reset(self):
        _, data = self.post_json('/api/ai/feedback', {'message': 'hi', 'reply': 'yo', 'rating': 'bad'})
        self.assertTrue(data['needsImprovement'])
        self.assertTrue(self.post_json('/api/ai/reset', {'sessionId': 't'})[1]['ok'])


if __name__ == '__main__':
    unittest.main()
