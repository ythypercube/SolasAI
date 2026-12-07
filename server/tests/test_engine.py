import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from solasai import rules  # noqa: E402
from solasai.engine import Engine  # noqa: E402
from solasai.knowledge import KnowledgeBase  # noqa: E402
from solasai.quality import looks_bad  # noqa: E402

PAIRS = [
    ('what should i do to build a basic iron farm in minecraft',
     'Build an iron farm with villagers and beds.', '[MINECRAFT]'),
    ('how do i make a starter house in minecraft',
     'Build a starter house with a bed, chests, and lighting.', '[MINECRAFT]'),
]


class RulesTests(unittest.TestCase):
    def test_arithmetic(self):
        self.assertEqual(rules.evaluate_math('what is 12 * (3 + 4)'), '84')
        self.assertEqual(rules.evaluate_math('7 / 2'), '3.5')

    def test_arithmetic_rejects_dangerous_input(self):
        self.assertIsNone(rules.evaluate_math('9 ** 9 ** 9'))
        self.assertIsNone(rules.evaluate_math('__import__("os")'))
        self.assertIsNone(rules.evaluate_math('1 / 0'))

    def test_unit_facts(self):
        self.assertEqual(rules.factual_reply('How many seconds are in an hour?'),
                         'There are 3,600 seconds in an hour.')
        self.assertEqual(rules.factual_reply('what is the capital of france'),
                         'The capital of France is Paris.')


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine(feedback_log=os.devnull)

    def test_gibberish_generation_falls_back_to_relevant_answer(self):
        prompt = 'How do I build a basic house in Minecraft?'
        engine = self.engine
        gibberish = 'A solid survid pla to thelote or is in foren is a a lororde orererd and ander.'
        self.assertTrue(looks_bad(gibberish))
        with patch.object(engine, 'knowledge', KnowledgeBase(PAIRS)), \
                patch.object(engine, 'generate', return_value=gibberish):
            answer, _ = engine.knowledge.lookup(prompt, [])
            self.assertIn('starter house', answer)
            self.assertIn('starter house', engine.answer(prompt, []))

    def test_chat_keeps_history_and_reset_clears_it(self):
        engine = self.engine
        engine.chat('s1', 'hello')
        self.assertEqual(len(engine.sessions['s1']), 2)
        engine.reset('s1')
        self.assertNotIn('s1', engine.sessions)

    def test_generation_runs_end_to_end(self):
        reply = self.engine.generate(self.engine.build_prompt([], 'tell me something'))
        self.assertIsInstance(reply, str)
        self.assertTrue(reply)


if __name__ == '__main__':
    unittest.main()
