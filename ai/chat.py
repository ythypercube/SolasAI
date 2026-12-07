#!/usr/bin/env python3
"""Talk to SolasAI in the terminal, using the exported model in ../server.

Run `python export.py` first if the model or datasets changed.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'server'))

from solasai import Engine  # noqa: E402


def main() -> None:
    engine = Engine()
    print('SolasAI chat. Type "reset" to start over, "quit" to leave.')
    while True:
        try:
            message = input('\nYou: ').strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not message:
            continue
        if message.lower() in {'quit', 'exit'}:
            return
        if message.lower() == 'reset':
            engine.reset('cli')
            print('Conversation reset.')
            continue
        print(f'SolasAI: {engine.chat("cli", message)}')


if __name__ == '__main__':
    main()
