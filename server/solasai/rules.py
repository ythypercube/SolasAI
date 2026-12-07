"""Deterministic answers: arithmetic, unit conversions, a few facts, greetings."""

import ast
import math
import operator
import os
import re
from datetime import datetime

from .knowledge import normalize

_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        return _BINARY_OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError('unsupported expression')


def evaluate_math(text: str) -> str | None:
    """Evaluate a plain arithmetic message such as "what is 12 * (3 + 4)"."""
    raw = normalize(text)
    if not raw:
        return None

    expr = raw
    for pattern in (r'what is (.+)', r'calculate (.+)', r'solve (.+)'):
        match = re.fullmatch(pattern, raw)
        if match:
            expr = match.group(1)
            break

    expr = expr.replace('x', '*').replace('times', '*').replace('plus', '+')
    expr = expr.replace('minus', '-').replace('divided by', '/').strip()
    if not re.fullmatch(r'[0-9\s+\-*/().]+', expr):
        return None

    try:
        value = _eval_node(ast.parse(expr, mode='eval'))
    except (ValueError, SyntaxError, ZeroDivisionError, RecursionError):
        return None
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    if abs(value - round(value)) < 1e-10:
        return str(int(round(value)))
    return f'{value:.6g}'


_UNIT_SECONDS = {
    'second': 1,
    'minute': 60,
    'hour': 3600,
    'day': 86400,
    'week': 7 * 86400,
    'year': 365 * 86400,
}
_UNIT_ALIASES = {
    'second': 'second', 'seconds': 'second', 'sec': 'second', 'secs': 'second',
    'minute': 'minute', 'minutes': 'minute', 'min': 'minute', 'mins': 'minute',
    'hour': 'hour', 'hours': 'hour', 'hr': 'hour', 'hrs': 'hour',
    'day': 'day', 'days': 'day',
    'week': 'week', 'weeks': 'week',
    'year': 'year', 'years': 'year',
}
_FACTS = [
    (r'how many months (are )?in (a|an|one) year', 'There are 12 months in a year.'),
    (r'what is the capital of france', 'The capital of France is Paris.'),
    (r'what is the capital of japan', 'The capital of Japan is Tokyo.'),
    (r'which planet is known as the red planet', 'Mars is known as the Red Planet.'),
    (r'what is h2o', 'H2O is water.'),
    (r'how many letters are in the english alphabet', 'There are 26 letters in the English alphabet.'),
]


def _format_count(value: float) -> tuple[str, float]:
    rounded = int(round(value)) if abs(value - round(value)) < 1e-9 else round(value, 2)
    if isinstance(rounded, int):
        return f'{rounded:,}', rounded
    return f'{rounded:,.2f}'.rstrip('0').rstrip('.'), rounded


def _unit_conversion(asked: str, quantity: float, container: str, article: bool = False) -> str | None:
    asked_unit, container_unit = _UNIT_ALIASES.get(asked), _UNIT_ALIASES.get(container)
    if not asked_unit or not container_unit or quantity <= 0:
        return None
    ratio = quantity * _UNIT_SECONDS[container_unit] / _UNIT_SECONDS[asked_unit]
    text, rounded = _format_count(ratio)
    asked_label = asked_unit if rounded == 1 else f'{asked_unit}s'
    if article:
        indefinite = 'an' if container_unit == 'hour' else 'a'
        return f'There are {text} {asked_label} in {indefinite} {container_unit}.'
    quantity_label = f'{int(quantity)}' if abs(quantity - int(quantity)) < 1e-9 else f'{quantity:g}'
    container_label = container_unit if abs(quantity - 1) < 1e-9 else f'{container_unit}s'
    return f'There are {text} {asked_label} in {quantity_label} {container_label}.'


def factual_reply(message: str) -> str | None:
    compact = re.sub(r"[^a-z0-9\s']+", '', normalize(message)).strip()
    if not compact:
        return None

    match = re.fullmatch(r'how many ([a-z]+) (?:are )?in (?:a|an|one) ([a-z]+)', compact)
    if match:
        reply = _unit_conversion(match.group(1), 1, match.group(2), article=True)
        if reply:
            return reply

    match = re.fullmatch(r'how many ([a-z]+) (?:are )?in (\d+(?:\.\d+)?) ([a-z]+)', compact)
    if match:
        reply = _unit_conversion(match.group(1), float(match.group(2)), match.group(3))
        if reply:
            return reply

    match = re.fullmatch(r'how many years until (\d{4})', compact)
    if match:
        target = int(match.group(1))
        current = int(os.getenv('CURRENT_YEAR_OVERRIDE', '0')) or datetime.now().year
        diff = target - current
        if diff > 0:
            return f'There are {diff} years until {target}.'
        if diff == 0:
            return f'{target} is this year.'
        return f'{target} was {abs(diff)} years ago.'

    for pattern, answer in _FACTS:
        if re.fullmatch(pattern, compact):
            return answer
    return None


def last_assistant_message(history: list[str]) -> str:
    for line in reversed(history):
        if line.startswith('Assistant: '):
            return line[11:].strip()
    return ''


def intent_reply(message: str, history: list[str]) -> str | None:
    """Answer greetings, simple facts and arithmetic without the model."""
    text = normalize(message)
    if not text:
        return None

    fact = factual_reply(message)
    if fact is not None:
        return fact

    if text in {'hi', 'hello', 'hey', 'yo'}:
        return 'yo, what do you need?'
    if text in {'thanks', 'thank you', 'thx'}:
        return "You're welcome."
    if text in {'bye', 'goodbye', 'see you'}:
        return 'Goodbye!'
    if text in {'who are you', 'what is your name'}:
        return 'just call me solas. what are we doing?'

    if text in {'explain more', 'more details', 'go deeper', 'elaborate'}:
        previous = last_assistant_message(history)
        if previous:
            return f'Sure. In simple terms: {previous}'
        return 'Sure. Ask a specific topic and I will explain it step by step.'

    if 'think in vertices' in text:
        return 'No. AI models do not think in vertices; they process text as tokens and vectors with probabilities.'

    result = evaluate_math(message)
    if result is not None:
        return f'The answer is {result}.'
    return None
