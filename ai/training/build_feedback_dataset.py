#!/usr/bin/env python3
"""
Convert logged low-quality chat events into auto-fix training examples.

Input: datasets/conversation/feedback_log.jsonl
Output: datasets/conversation/feedback_autofix.txt (User/Assistant pairs)
Optional: merge examples into datasets/conversation/general_chat.txt

Usage:
  python training/build_feedback_dataset.py
  python training/build_feedback_dataset.py --merge
"""

import argparse
import json
import os
import sys
from typing import Iterable

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'server'))

from solasai import Engine, rules  # noqa: E402
from solasai.quality import clean_reply  # noqa: E402

CONVERSATION_DIR = os.path.join(HERE, '..', 'datasets', 'conversation')
FEEDBACK_LOG = os.path.join(CONVERSATION_DIR, 'feedback_log.jsonl')
AUTOFIX_DATA = os.path.join(CONVERSATION_DIR, 'feedback_autofix.txt')
MAIN_DATA = os.path.join(CONVERSATION_DIR, 'general_chat.txt')


def load_feedback_events(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    events = []
    with open(path, 'r', encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return events


def parse_existing_pairs(path: str) -> set[tuple[str, str]]:
    if not os.path.exists(path):
        return set()
    pairs: set[tuple[str, str]] = set()
    pending_user = None
    with open(path, 'r', encoding='utf-8') as handle:
        for raw in handle:
            line = raw.strip()
            if line.startswith('User: '):
                pending_user = line[6:].strip()
            elif line.startswith('Assistant: ') and pending_user:
                pairs.add((pending_user, line[11:].strip()))
                pending_user = None
    return pairs


def improved_answer(engine: Engine, question: str) -> str | None:
    question = str(question or '').strip()
    if not question:
        return None

    direct = rules.factual_reply(question)
    if direct:
        return clean_reply(direct)

    math_value = rules.evaluate_math(question)
    if math_value is not None:
        return clean_reply(f'The answer is {math_value}.')

    retrieval, score = engine.knowledge.lookup(question, [])
    if retrieval and score >= 0.80:
        return clean_reply(retrieval)

    return None


def iter_autofix_pairs(engine: Engine, events: Iterable[dict]) -> Iterable[tuple[str, str]]:
    for event in events:
        if not event.get('needsImprovement'):
            continue
        question = str(event.get('user', '')).strip()
        answer = improved_answer(engine, question)
        if not answer:
            continue
        if answer.lower().startswith('i am still learning'):
            continue
        if 'ask a specific question' in answer.lower():
            continue
        yield question, answer


def write_pairs(path: str, pairs: list[tuple[str, str]]):
    with open(path, 'w', encoding='utf-8') as handle:
        for question, answer in pairs:
            handle.write(f'User: {question}\n')
            handle.write(f'Assistant: {answer}\n')


def append_unique_pairs(path: str, pairs: list[tuple[str, str]]):
    existing = parse_existing_pairs(path)
    to_add = [(q, a) for q, a in pairs if (q, a) not in existing]
    if not to_add:
        return 0

    with open(path, 'a', encoding='utf-8') as handle:
        for question, answer in to_add:
            handle.write(f'\nUser: {question}\n')
            handle.write(f'Assistant: {answer}\n')
    return len(to_add)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--feedback-log', type=str, default=FEEDBACK_LOG)
    parser.add_argument('--output', type=str, default=AUTOFIX_DATA)
    parser.add_argument('--merge', action='store_true')
    parser.add_argument('--merge-target', type=str, default=MAIN_DATA)
    args = parser.parse_args()

    engine = Engine()
    events = load_feedback_events(args.feedback_log)
    pairs = list(dict.fromkeys(iter_autofix_pairs(engine, events)))

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    write_pairs(args.output, pairs)
    print(f'Autofix pairs written: {len(pairs)} -> {args.output}')

    if args.merge:
        added = append_unique_pairs(args.merge_target, pairs)
        print(f'Merged unique pairs: {added} -> {args.merge_target}')

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
