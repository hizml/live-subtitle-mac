"""Choose a prefix of complete English words to commit in uninterrupted speech."""

# A conjunction may introduce a new subject or just another item in a list.
_SUBJECT = set('i you he she it we they there everyone anyone somebody nobody everybody someone'.split())
_MARKER = set('and or but yet so because although though when whenever while since whereas then'.split())
# Keep a condition with its instruction. Splitting before "if" can turn a
# conditional into an unconditional request on the single-line display.
_CONDITION = {'if', 'unless'}
_DET = set('a an the these those this that my our his her its their your every another some any'.split())
_PREP = set('in on at by for with from of about during over into after before without through under between'.split())
_AUX = set('is am are was were be been being have has had do does did will would can could should may might must shall'.split())
_OPEN = _DET | _PREP | _AUX | _MARKER | _CONDITION | _SUBJECT | set('to as which who whose where what not mr dr mrs ms prof'.split())
_NUMBER = set(('one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen '
               'sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety '
               'hundred thousand million billion point').split())


def choose_break(words):
    """Prefer a clause with its own subject, otherwise cap at 24 complete words."""
    if len(words) < 8:
        return 0
    lower = [w.lower().strip('.,!?:;"()') for w in words]

    def safe(i):
        before = lower[i - 1]
        if before in {'later', 'early', 'carry', 'go', 'keep', 'move', 'hold'} and lower[i] == 'on':
            return False
        return (before and before not in _OPEN and before not in _NUMBER and not before[-1].isdigit()
                and not (words[i-1][:1].isupper() and words[i][:1].isupper()))

    for i in range(6, min(len(words) - 1, 24)):
        if i < 8 and not words[i - 1].endswith(','):
            continue
        if lower[i] not in _MARKER or not safe(i):
            continue
        subject = lower[i + 1].replace('’', "'").split("'")[0]
        if subject in _SUBJECT:
            return i
        # Require more evidence before splitting "and the ...", e.g. a list.
        if (subject in _DET or words[i + 1][:1].isupper()) and any(
                w in _AUX or w.endswith('ed') for w in lower[i+2:i+5]):
            return i

    if len(words) >= 20:
        for i in range(min(23, len(words) - 1), 13, -1):
            if lower[i] in _MARKER | _PREP | _CONDITION and safe(i):
                return i
    if len(words) >= 24:
        return next((i for i in range(23, 13, -1) if safe(i)), 24)
    return 0
