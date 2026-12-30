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
        # A partitive needs its complement, even near the length cap.
        if lower[i] == 'of' and before in {
                'all', 'both', 'each', 'either', 'neither', 'none', 'most',
                'many', 'few', 'half', 'rest', 'lot', 'part', 'much', 'out'}:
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


# Pause policy for a monotonic stream of English wordpieces.
_SUBORDINATE = _CONDITION | {'although', 'though', 'when', 'while', 'because', 'before', 'after'}
_UNFINISHED = _OPEN | _NUMBER | set(
    'never no either neither nor all each both more most very such really still just only '
    'whom how why than also minus plus negative positive point un dis mis non anti'.split())
_QUESTION = {'why', 'how', 'what', 'who', 'where', 'when', 'which', 'whose'}
_FINITE = _AUX - {'been', 'being', 'be'}
_COMPLEMENT = set(
    'want wants wanted need needs needed think thinks thought know knows knew '
    'believe believes feel feels felt hope wish remember see expect said'.split())


def expects_complement(tail):
    return tail in _AUX or tail in {'no', 'not', 'never'} or tail.endswith(("n't", "n’t"))


def pause_ready(text, age, silence):
    """Check elapsed time since the last token and sample-based trailing quiet.

    A real pause can confirm a stable clause after two 160 ms hops. In a
    noisy room require a much longer token gap. The caller retains the
    original 1.75 s fallback and the longer introductory-phrase timeout.
    """
    if age < .36 or (silence < .56 and age < 1.44):
        return False
    if not text or text.endswith((':', '-', '…')):
        return False
    # Allow an abbreviated ending or a decimal to settle, but not during
    # the ordinary short pause before a surname or unit.
    if text.endswith('.'):
        return silence >= 1.12 and age >= .65
    words = text.lower().replace('’', "'").split()
    if not words:
        return False
    first = int(len(words) > 1 and words[0] in {'and', 'but', 'so'})
    # A condition or introductory clause may be followed by a long pause.
    if words[first] in _SUBORDINATE and ',' not in text:
        return False
    last = words[-1].rstrip(',')
    normal = silence >= .85 and age >= .45
    # "Do this" and "like that" can end a sentence. A determiner usually
    # needs its noun. Allow a one-word reply at the old silence threshold.
    if len(words) == 1 and last in _SUBJECT:
        return normal
    object_end = (last in {'this', 'that'} and len(words) > 1
                  and words[-2] in _PREP | {'like', 'do'})
    if last in _AUX:
        return silence >= 1.12 and age >= .65
    if (not last or last[-1].isdigit() or last.endswith("n't")
            or (last in _UNFINISHED and not object_end)):
        return False
    if normal:
        return True

    # Don't let a question mark arrive after an accelerated commit. A
    # leading subordinate clause ("When ..., I ...") is not an inversion.
    if words[first] in _SUBORDINATE:
        first = next(i + 1 for i, word in enumerate(words) if ',' in word)
    if first >= len(words) or words[first].split("'")[0] in _FINITE:
        return False
    if any(w.split("'")[0] in _QUESTION for w in words[first:]):
        return False

    # Avoid partial words and names. A capitalised noun such as United
    # should not count as a predicate just because it ends with "ed".
    raw = text.split()
    if (len(words) < 3 or text.endswith(',') or last in _COMPLEMENT
            or not last.isalpha() or len(last) < 4 or raw[-1][0].isupper()):
        return False
    return any(w in _FINITE or w.endswith(("'s", "'re", "'ve", "'ll", "n't"))
               or (len(w) > 4 and w.endswith('ed') and raw[i].islower())
               for i, w in enumerate(words[:-1]) if i >= first)
