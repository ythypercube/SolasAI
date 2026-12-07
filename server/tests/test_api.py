import os
import sys
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'api'))
os.environ['FEEDBACK_LOG_PATH'] = os.devnull

import ai  # noqa: E402  (server/api/ai.py)


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = ai.app.test_client()

    def test_health(self):
        data = self.client.get('/api/ai/health').get_json()
        self.assertTrue(data['ok'])
        self.assertGreater(data['knowledgePairs'], 0)

    def test_chat(self):
        res = self.client.post('/api/ai/chat', json={'sessionId': 't', 'message': 'what is 2 + 2'})
        self.assertEqual(res.get_json()['reply'], 'The answer is 4.')

    def test_chat_plain_returns_text(self):
        res = self.client.post('/api/ai/chat-plain', json={'message': 'thanks'})
        self.assertEqual(res.mimetype, 'text/plain')
        self.assertEqual(res.get_data(as_text=True), "You're welcome.")

    def test_stateless_history_is_used(self):
        res = self.client.post('/api/ai/chat', json={
            'message': 'explain more',
            'history': ['User: hi', 'Assistant: Hello there friend.'],
        })
        self.assertIn('Hello there friend.', res.get_json()['reply'])

    def test_validation(self):
        self.assertEqual(self.client.post('/api/ai/chat', json={}).status_code, 400)
        self.assertEqual(self.client.post('/api/ai/chat-plain', json={'message': ' '}).status_code, 400)
        self.assertEqual(self.client.post('/api/ai/feedback', json={}).status_code, 400)

    def test_feedback_and_reset(self):
        res = self.client.post('/api/ai/feedback', json={'message': 'hi', 'reply': 'yo', 'rating': 'bad'})
        self.assertTrue(res.get_json()['needsImprovement'])
        self.assertTrue(self.client.post('/api/ai/reset', json={'sessionId': 't'}).get_json()['ok'])


if __name__ == '__main__':
    unittest.main()
