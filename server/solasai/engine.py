"""SolasAI chat engine: rules -> retrieval -> the SolasGPT model -> safe fallback."""

import json
import os
import re
from datetime import datetime, timezone

from . import rules
from .knowledge import KnowledgeBase, detect_context, load_pairs, normalize
from .model import SolasGPT
from .quality import clean_reply, is_low_quality_reply, looks_bad

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
HISTORY_TURNS = 8
RETRIEVAL_TRUSTED = 0.55   # a retrieval match this good beats generation
RETRIEVAL_FALLBACK = 0.35  # weaker matches are still better than a bad generation


def _default_feedback_log() -> str:
    if os.getenv('VERCEL'):
        return '/tmp/solasai_feedback.jsonl'  # the deployment filesystem is read-only
    repo = os.path.join(DATA_DIR, '..', '..', '..')
    return os.path.normpath(os.path.join(repo, 'ai', 'datasets', 'conversation', 'feedback_log.jsonl'))


def fallback_reply(message: str) -> str:
    """Last resort when neither retrieval nor generation produced something usable."""
    compact = normalize(message)
    if not compact:
        return ('I will assume you want a clear answer. Here is the best approach: '
                'define your goal, provide key details, and I will give a direct solution.')

    # Specific facts/stats are things this model has no reliable data for.
    if re.match(r'^(who|what|when|where|which|how (many|much|old|long))\b', compact):
        return ("I don't have reliable up-to-date facts or stats for that. "
                "I can help with general knowledge, Python, Minecraft, or just chatting.")

    topic = re.sub(r'^(what|who|when|where|which|why|how|can|could|would|should|is|are|do|does|did)\b\s*',
                   '', compact).strip(' ?.!') or compact[:60]
    return clean_reply(
        f'I will assume the most likely intent is practical help with {topic}. '
        'Start by defining the goal, listing the important inputs, doing the first sensible step, '
        'and checking the result before continuing. '
        'If you want a more exact answer, you can give me a little more context and I can make '
        'the explanation more specific.'
    )


class Engine:
    def __init__(self, data_dir: str = DATA_DIR, feedback_log: str | None = None):
        self.model = SolasGPT(os.path.join(data_dir, 'weights.npz'), os.path.join(data_dir, 'vocab.json'))
        self.knowledge = KnowledgeBase(load_pairs(os.path.join(data_dir, 'knowledge.jsonl.gz')))
        self.feedback_log = feedback_log or os.getenv('FEEDBACK_LOG_PATH') or _default_feedback_log()
        self.sessions: dict[str, list[str]] = {}

    # -- conversation ---------------------------------------------------------

    @staticmethod
    def build_prompt(history: list[str], message: str) -> str:
        lines = history[-(HISTORY_TURNS * 2):]
        lines.append('System: Give a clear answer with helpful detail. '
                     'When useful, include a short explanation or a few steps.')
        lines.append(f'{detect_context(message)} User: {message}')
        lines.append('Assistant:')
        return '\n'.join(lines)

    def generate(self, prompt: str) -> str:
        return clean_reply(self.model.generate(prompt, max_new_tokens=120, temperature=0.45, top_k=16)) or '...'

    def answer(self, message: str, history: list[str]) -> str:
        rule = rules.intent_reply(message, history)
        if rule:
            return clean_reply(rule)

        # The character-level model can write fluent-looking nonsense, while the
        # dataset answers are real text, so trust a decent retrieval match first.
        best_answer, score = self.knowledge.lookup(message, history)
        if best_answer and score >= RETRIEVAL_TRUSTED:
            return clean_reply(best_answer)

        reply = self.generate(self.build_prompt(history, message))
        if looks_bad(reply) or is_low_quality_reply(reply)[0]:
            if best_answer and score >= RETRIEVAL_FALLBACK:
                return clean_reply(best_answer)
            return fallback_reply(message)
        return clean_reply(reply)

    def chat(self, session_id: str, message: str, history: list[str] | None = None) -> str:
        """Answer a message and remember the exchange for the session.

        `history` lets stateless callers (serverless cold starts) supply the prior
        turns as "User: ..." / "Assistant: ..." lines.
        """
        past = history if history is not None else self.sessions.get(session_id, [])
        reply = self.answer(message, past)
        self.log(session_id, message, reply)
        self.sessions[session_id] = (past + [f'User: {message}', f'Assistant: {reply}'])[-(HISTORY_TURNS * 2):]
        return reply

    def reset(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)

    # -- feedback -------------------------------------------------------------

    def _append(self, event: dict) -> bool:
        event = {'ts': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'), **event}
        try:
            os.makedirs(os.path.dirname(self.feedback_log), exist_ok=True)
            with open(self.feedback_log, 'a', encoding='utf-8') as handle:
                handle.write(json.dumps(event, ensure_ascii=False) + '\n')
            return True
        except OSError:
            return False

    def log(self, session_id: str, message: str, reply: str) -> None:
        needs_improvement, reason = is_low_quality_reply(reply)
        self._append({'sessionId': session_id, 'user': message, 'assistant': reply,
                      'needsImprovement': needs_improvement, 'reason': reason})

    def feedback(self, session_id: str, message: str, reply: str, rating: str, improvement: str) -> dict:
        rating = normalize(rating)
        positive = rating in {'✓', '✅', 'tick', 'good', '1', 'yes', 'y'}
        negative = rating in {'✗', '❌', 'x', 'bad', '0', 'no', 'n'}
        reason = 'user-negative-feedback' if negative else ('user-positive-feedback' if positive else 'user-feedback')
        needs_improvement = not positive
        stored = self._append({
            'sessionId': session_id, 'user': message, 'assistant': reply, 'rating': rating,
            'improvement': improvement, 'needsImprovement': needs_improvement, 'reason': reason,
        })
        return {'stored': stored, 'rating': rating, 'needsImprovement': needs_improvement}
