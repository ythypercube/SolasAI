"""Knowledge base: Q&A pairs from the datasets plus a TF-IDF retrieval index."""

import gzip
import json
import math
import os
import re
from collections import Counter

DATASET_DIRS = ('conversation', 'minecraft', 'coding')
DEFAULT_CONTEXT = '[CHAT]'

STOPWORDS = {
    'a', 'an', 'the', 'is', 'are', 'in', 'on', 'at', 'of', 'for', 'to', 'and',
    'or', 'do', 'does', 'did', 'can', 'could', 'would', 'should', 'how', 'what',
    'when', 'where', 'why', 'which', 'who', 'whom', 'this', 'that', 'these', 'those',
    'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'my', 'your', 'our', 'their',
    'there', 'many', 'much', 'be', 'as', 'with', 'about', 'into', 'from', 'by', 'one',
}
# Words that appear in many unrelated questions and say nothing about the topic.
GENERIC_TERMS = {
    'basic', 'best', 'build', 'create', 'explain', 'give', 'help', 'make',
    'minecraft', 'show', 'simple', 'tell', 'use', 'way', 'write',
}

Pair = tuple[str, str, str]  # (question, answer, context marker)


def normalize(text: str) -> str:
    return re.sub(r'\s+', ' ', text.lower()).strip()


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", normalize(text))


def tokenize(text: str) -> list[str]:
    tokens = words(text)
    return [t for t in tokens if t not in STOPWORDS] or tokens


def focus_terms(tokens: list[str]) -> set[str]:
    return {t for t in tokens if t not in STOPWORDS and t not in GENERIC_TERMS}


def parse_pairs(lines) -> list[Pair]:
    """Extract (question, answer, context) from `[CTX] User:` / `Assistant:` lines."""
    pairs: list[Pair] = []
    pending_user = None
    pending_context = DEFAULT_CONTEXT
    for raw in lines:
        line = raw.strip()
        if ' User: ' in line or line.startswith('User: '):
            if line.startswith('['):
                end = line.find(']')
                if end > 0:
                    pending_context = line[:end + 1]
            pending_user = line[line.find('User: ') + 6:].strip()
        elif line.startswith('Assistant: ') and pending_user:
            pairs.append((pending_user, line[11:].strip(), pending_context))
            pending_user = None
            pending_context = DEFAULT_CONTEXT
    return pairs


def load_dataset_pairs(datasets_dir: str) -> list[Pair]:
    """Read every .txt dataset file and return unique pairs in file order."""
    pairs: list[Pair] = []
    for sub in DATASET_DIRS:
        folder = os.path.join(datasets_dir, sub)
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            if name.endswith('.txt'):
                with open(os.path.join(folder, name), encoding='utf-8') as handle:
                    pairs.extend(parse_pairs(handle))
    return list(dict.fromkeys(pairs))


def save_pairs(pairs: list[Pair], path: str) -> None:
    with gzip.open(path, 'wt', encoding='utf-8') as handle:
        for pair in pairs:
            handle.write(json.dumps(pair, ensure_ascii=False) + '\n')


def load_pairs(path: str) -> list[Pair]:
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        return [tuple(json.loads(line)) for line in handle if line.strip()]


def _norm(vector: dict[str, float]) -> float:
    return math.sqrt(sum(v * v for v in vector.values()))


def _cosine(a: dict[str, float], a_norm: float, b: dict[str, float], b_norm: float) -> float:
    if a_norm <= 0 or b_norm <= 0:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(value * b.get(token, 0.0) for token, value in a.items()) / (a_norm * b_norm)


def _jaccard(a: str, b: str) -> float:
    a_tokens, b_tokens = set(words(a)), set(words(b))
    if not a_tokens or not b_tokens:
        return 0.0
    return len(a_tokens & b_tokens) / len(a_tokens | b_tokens)


def detect_context(message: str) -> str:
    """Classify a message as [CODE], [MINECRAFT] or [CHAT] by keyword."""
    lowered = message.lower()
    code = [
        'python', 'code', 'function', 'loop', 'variable', 'class', 'program',
        'error', 'debug', 'syntax', 'import', 'def', 'return',
        'list', 'dict', 'string', 'array', 'algorithm', 'script', 'programming',
    ]
    minecraft = [
        'minecraft', 'diamond', 'craft', 'mine', 'block', 'mob', 'creeper',
        'ender', 'dragon', 'farm', 'redstone', 'pickaxe', 'ore', 'spawn',
        'biome', 'nether', 'village', 'enchant', 'potion', 'build', 'survival',
    ]
    if any(re.search(rf'\b{re.escape(k)}\b', lowered) for k in code):
        return '[CODE]'
    if any(re.search(rf'\b{re.escape(k)}\b', lowered) for k in minecraft):
        return '[MINECRAFT]'
    return DEFAULT_CONTEXT


class KnowledgeBase:
    def __init__(self, pairs: list[Pair]):
        self.pairs = pairs
        question_tokens = [tokenize(q) for q, _, _ in pairs]

        doc_freq: Counter[str] = Counter()
        for tokens in question_tokens:
            doc_freq.update(set(tokens))
        doc_count = max(1, len(pairs))
        self.idf = {t: math.log((1 + doc_count) / (1 + f)) + 1.0 for t, f in doc_freq.items()}

        self.vectors = [self._vector(tokens) for tokens in question_tokens]
        self.norms = [_norm(vector) for vector in self.vectors]
        self.by_term: dict[str, list[int]] = {}
        for index, tokens in enumerate(question_tokens):
            for term in focus_terms(tokens):
                self.by_term.setdefault(term, []).append(index)

    def _vector(self, tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        total = max(1, sum(counts.values()))
        return {t: (c / total) * self.idf[t] for t, c in counts.items() if t in self.idf}

    def lookup(self, message: str, history: list[str]) -> tuple[str | None, float]:
        """Best stored answer for the message and its similarity score (0..1)."""
        query = normalize(message)
        if not query or not self.pairs:
            return None, 0.0

        query_tokens = tokenize(query)
        query_focus = focus_terms(query_tokens)
        if not query_focus:
            return None, 0.0

        query_vector = self._vector(query_tokens)
        query_norm = _norm(query_vector)
        if query_norm <= 0:
            return None, 0.0

        history_text = normalize(' '.join(history[-4:]))
        history_vector = self._vector(tokenize(history_text)) if history_text else {}
        history_norm = _norm(history_vector)

        context = detect_context(message)
        candidates = sorted({i for term in query_focus for i in self.by_term.get(term, ())})

        best_index, best_score = None, 0.0
        for index in candidates:
            if self.pairs[index][2] != context:
                continue
            score = _cosine(query_vector, query_norm, self.vectors[index], self.norms[index])
            if history_norm > 0:
                score += 0.08 * _cosine(history_vector, history_norm, self.vectors[index], self.norms[index])
            score = min(score, 1.0)
            if score > best_score:
                best_index, best_score = index, score

        if best_index is None:
            return None, 0.0

        # One rare shared word can give a deceptively high cosine score; require
        # real word overlap with the matched question before trusting it.
        overlap = _jaccard(query, self.pairs[best_index][0])
        if overlap < 0.2:
            best_score *= overlap / 0.2
        return self.pairs[best_index][1], min(best_score, 1.0)
