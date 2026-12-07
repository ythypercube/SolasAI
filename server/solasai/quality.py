"""Reply cleanup and quality checks for the character-level model's output."""

import re

from .knowledge import normalize


def clean_reply(text: str) -> str:
    reply = text.replace('\r', ' ').strip()
    reply = reply.split('\nUser:')[0].split('\nAssistant:')[0].strip()
    reply = re.sub(r'\s+', ' ', reply)
    reply = re.sub(r'(.)\1{4,}', r'\1\1', reply)
    reply = reply.lstrip(':;- ').strip()
    if reply and reply[0].islower():
        reply = reply[0].upper() + reply[1:]
    if len(reply) > 420:
        reply = reply[:420].rsplit(' ', 1)[0].strip()

    if reply and reply[-1] not in '.!?':
        for mark in '.!?':
            cut = reply.rfind(mark)
            if cut >= max(20, int(len(reply) * 0.5)):
                reply = reply[: cut + 1]
                break
        if reply and reply[-1] not in '.!?':
            reply = f"{reply}."
    return reply


def is_low_quality_reply(reply: str) -> tuple[bool, str]:
    text = normalize(reply)
    if not text:
        return True, 'empty'

    generic_markers = [
        'i am still learning',
        'ask a specific question',
        'i could not understand that'
    ]
    for marker in generic_markers:
        if marker in text:
            return True, f'generic:{marker}'

    if len(text.split()) < 3:
        return True, 'too_short'
    return False, ''


# Small char-level model can produce text that *looks* English (right vowel
# ratio, plausible word lengths) but is actually invented words. Catch that by
# checking how many tokens are real common words.
COMMON_ENGLISH_WORDS = {
    'a', 'an', 'the', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them',
    'my', 'your', 'his', 'its', 'our', 'their', 'this', 'that', 'these', 'those', 'is', 'am', 'are',
    'was', 'were', 'be', 'been', 'being', 'do', 'does', 'did', 'have', 'has', 'had', 'will', 'would',
    'can', 'could', 'should', 'shall', 'may', 'might', 'must', 'not', 'no', 'yes', 'and', 'or', 'but',
    'so', 'if', 'then', 'than', 'because', 'as', 'of', 'to', 'in', 'on', 'at', 'by', 'for', 'with',
    'about', 'against', 'between', 'into', 'through', 'during', 'before', 'after', 'above', 'below',
    'from', 'up', 'down', 'out', 'off', 'over', 'under', 'again', 'further', 'once', 'here', 'there',
    'when', 'where', 'why', 'how', 'what', 'which', 'who', 'whom', 'all', 'any', 'both', 'each', 'few',
    'more', 'most', 'other', 'some', 'such', 'only', 'own', 'same', 'just', 'very', 'too', 'really',
    'good', 'bad', 'great', 'nice', 'sure', 'okay', 'ok', 'well', 'like', 'want', 'need', 'help',
    'know', 'think', 'get', 'got', 'going', 'go', 'make', 'made', 'take', 'see', 'look', 'say', 'said',
    'tell', 'told', 'ask', 'day', 'today', 'time', 'thing', 'things', 'way', 'work', 'try', 'use',
    'feel', 'feeling', 'sorry', 'thanks', 'thank', 'please', 'hello', 'hi', 'hey', 'yes', 'yeah',
    'love', 'hate', 'happy', 'sad', 'fun', 'funny', 'game', 'games', 'play', 'playing', 'one', 'two',
    'first', 'last', 'new', 'old', 'still', 'also', 'even', 'much', 'many', 'little', 'lot', 'right',
    'wrong', 'never', 'always', 'something', 'someone', 'anything', 'everything', 'nothing',
}


SHORT_ENGLISH_WORDS = {
    'a', 'i', 'to', 'of', 'in', 'on', 'at', 'by', 'an', 'or', 'so', 'no', 'do', 'if', 'is',
    'am', 'we', 'he', 'my', 'us', 'be', 'as', 'it', 'up', 'go',
}


def looks_like_real_words(text: str, min_ratio: float = 0.55) -> bool:
    words = re.findall(r"[a-zA-Z']+", text.lower())
    if len(words) < 4:
        return True  # too short to judge reliably
    recognized = sum(
        1 for w in words
        if w in COMMON_ENGLISH_WORDS or (len(w) <= 2 and w in SHORT_ENGLISH_WORDS)
    )
    return (recognized / len(words)) >= min_ratio


def looks_bad(text: str) -> bool:
    reply = clean_reply(text)
    if len(reply) < 2:
        return True
    if 'User:' in reply or 'Assistant:' in reply:
        return True
    letters = sum(ch.isalpha() for ch in reply)
    spaces = sum(ch.isspace() for ch in reply)
    good_chars = sum(ch.isalnum() or ch in " .,?!'\"-" for ch in reply)
    if good_chars / max(1, len(reply)) < 0.85:
        return True
    if letters / max(1, len(reply) - spaces) < 0.45:
        return True
    words = reply.split()
    if len(words) >= 3 and len(set(words[: min(8, len(words))])) <= 2:
        return True
    # Detect gibberish-like output with too few vowels and very long nonsense tokens.
    letters_only = ''.join(ch.lower() for ch in reply if ch.isalpha())
    if letters_only:
        vowels = sum(ch in 'aeiou' for ch in letters_only)
        vowel_ratio = vowels / max(1, len(letters_only))
        if len(letters_only) >= 30 and vowel_ratio < 0.24:
            return True
    if any(len(token) >= 14 and re.fullmatch(r"[a-zA-Z]+", token) for token in words):
        return True
    if any(token in reply.lower() for token in ['asisistat', 'llllist', 'feryere']):
        return True
    if not looks_like_real_words(reply):
        return True
    return False
