#!/usr/bin/env python3
"""Remove duplicate `User:` / `Assistant:` pairs from the dataset files.

A pair is dropped when the same (question, answer) already appeared earlier,
in the same file or in a file processed before it. Specialised datasets are
processed first so the broad general_chat.txt gives up its overlapping lines.

Usage:
  python datasets/dedupe.py            # rewrite files in place
  python datasets/dedupe.py --dry-run  # only report what would be removed
"""

import argparse
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = [
    'coding/code_examples.txt',
    'coding/python_qa.txt',
    'coding/synthetic_code.txt',
    'coding/autofix_examples.txt',
    'minecraft/gameplay_knowledge.txt',
    'minecraft/synthetic_knowledge.txt',
    'minecraft/agent_gameplay.txt',
    'minecraft/youtube_tutorials.txt',
    'conversation/definitions_qa.txt',
    'conversation/smalltalk_qa.txt',
    'conversation/smalltalk_qa_2.txt',
    'conversation/synthetic_conversations.txt',
    'conversation/general_chat.txt',
    'conversation/expanded_dialogue.txt',
]
REPLY_PREFIXES = ('Assistant: ', 'Agent: ')


def is_user_line(line: str) -> bool:
    return line.startswith('User: ') or ' User: ' in line


def dedupe_lines(lines: list[str], seen: set) -> tuple[list[str], int]:
    kept: list[str] = []
    removed = 0
    i = 0
    while i < len(lines):
        line = lines[i].rstrip('\n')
        nxt = lines[i + 1].rstrip('\n') if i + 1 < len(lines) else ''
        if is_user_line(line) and nxt.startswith(REPLY_PREFIXES):
            key = (line.strip(), nxt.strip())
            if key in seen:
                removed += 1
                i += 2
                if i < len(lines) and not lines[i].strip():
                    i += 1  # drop the blank separator that followed the pair
                continue
            seen.add(key)
            kept.extend([lines[i], lines[i + 1]])
            i += 2
            continue
        kept.append(lines[i])
        i += 1
    return kept, removed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    seen: set = set()
    for rel in ORDER:
        path = os.path.join(HERE, rel)
        if not os.path.exists(path):
            continue
        with open(path, encoding='utf-8') as handle:
            lines = handle.readlines()
        kept, removed = dedupe_lines(lines, seen)
        print(f'{rel}: removed {removed} duplicate pairs')
        if removed and not args.dry_run:
            with open(path, 'w', encoding='utf-8') as handle:
                handle.writelines(kept)


if __name__ == '__main__':
    main()
