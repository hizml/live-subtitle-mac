"""Contextual terms for ambiguous English captions, not transcript replacements.

Only fixed glossary entries go to the model. It never has to regenerate the
previous sentence and cannot mistake that sentence for an instruction.
"""
import re

_STUDENT = re.compile(
    r'\b(?:dropped out of|dropping out of|drop out of|withdrew from|withdrawing from|'
    r'left|enrolled in)\s+(?:[\w-]+\s+){0,4}(?:college|university|school)\b|'
    r'\b(?:full[ -]time student|lectures? without registering|auditing classes)\b', re.I)
_OTHER = re.compile(
    r'\b(?:job|jobs|work(?:ed|ing)?|employ\w*|staff|shift|position|intern(?:ship)?|hired|professor|'
    r'teach\w*|lecturer|clinic|patient|hospital|shop|store|bookstore|club|visitors?|'
    r'smok\w*|drinking|team|business|company|volunteer\w*|office|coach|manager|'
    r'tutor|client|doctor|dentist|nurse|appointment|customer|gym)\b', re.I)
_VISIT = re.compile(r'\bas (?:a |an )?drop[- ]in(?=$|[.!?,;:]|\s+(?:for|before|until|and|at|in|to)\b)', re.I)
_QUIT = re.compile(r'\bquit(?:[.!?,;:]|\s+(?:after|before|in|at|for good|altogether)\b|$)', re.I)
_AUDIT = re.compile(r'\b(?:sat|sit|sitting) in on (?:the |a |some )?(?:class(?:es)?|lectures?|seminars?)\b', re.I)
_DENIED = re.compile(r"\b(?:not|never|didn't|didn’t)\s+(?:drop|withdraw|leave|enroll)\b", re.I)


_AUTHOR = re.compile(
    r'\b(?:make|makes|making|made)'
    r'\s+(?:(?:a|an|the|some|several|my|our|new|practice|weekly|short|final|math|pop|two)\s+){0,3}'
    r'(?:quiz(?:zes)?|tests?|exams?)\b', re.I)
_TEACHING = re.compile(r'\b(?:teachers?|instructors?|professors?|tutors?|educators?|teaching|teach|taught)\b', re.I)
_OTHER_TEST = re.compile(
    r'\b(?:lab|laboratory|clinical|patient|blood|software|unit|engineer|diagnostic|experiment|'
    r'grades?|scores?|results?|taking|take|took|easier|harder|difficult|easy|mandatory|optional|available|accessible)\b', re.I)


def _preparing_assessment(text, previous):
    match = _AUTHOR.search(text)
    if not match or _OTHER_TEST.search(text):
        return False
    # "A test run" and "make a test available" are not authorship.
    # Only hint for a complete object, conjunction or prepositional phrase.
    rest = text[match.end():].lstrip()
    if not rest and re.search(r'\bthe (?:test|exam|quiz)\b', match.group(), re.I):
        # A partial "made the test" frequently continues with a complement.
        return False
    if rest and not re.match(r"(?:[^\w'’-]|(?:and|or|for|on|with|in|about|from|of|to|at|before|after|during|overnight|yesterday|today)\b)", rest, re.I):
        return False
    # The teacher must be the author, not a teacher mentioned after the
    # object or the person who made the student take the exam.
    subject = text[:match.start()].rstrip()
    if re.search(r'\b(?:students?|pupils?|classmates?|we had to|made me|made us)\b', subject, re.I):
        return False
    if _TEACHING.search(subject) or re.search(r'\bfor (?:my|our) students\b', text, re.I):
        return True
    return bool(re.search(r'\b(?:I|we)$', subject, re.I)
                and re.search(r"\b(?:I|we)(?:'m|'re| was| am| were| are| used to)? "
                              r"(?:(?:a|an|the|math|school|high|english) ){0,4}"
                              r"(?:teachers?|instructors?|professors?|tutors?|teach|taught|teaching)\b",
                              previous, re.I)
                and not _OTHER_TEST.search(previous))


def translation_terms(text, previous=''):
    if _preparing_assessment(text, previous):
        return ('make 编写', 'quiz 测验题', 'test 考试题')
    # A degree-level term is already unambiguous within a single clause.
    # Do not guess the student's degree from the word 'senior' alone.
    if re.search(r'\bsenior thesis\b', text, re.I):
        return ('senior thesis 毕业论文',)
    if re.search(r'\bundergraduate thesis\b', text, re.I):
        return ('undergraduate thesis 本科毕业论文',)
    visitor = _VISIT.search(text)
    audit = _AUDIT.search(text)
    leaving = _QUIT.search(text)
    if not (visitor or audit or leaving):
        return ()
    # For a new standalone sentence require first-person continuity. A
    # college name alone can equally well be an employer or a location.
    if not _STUDENT.search(text):
        if not (_STUDENT.search(previous) and re.search(r'\b(?:I|we)\b', previous, re.I)):
            return ()
        if not (re.match(r'(?i)^(?:and |but |so |then )?(?:I|we)\b', text)
                or (previous.endswith((',', ';')) and re.match(r'(?i)^(?:and|but|then|yet)\b', text))):
            return ()
    context = previous + ' ' + text
    if _OTHER.search(context) or _DENIED.search(context):
        return ()
    terms = []
    if visitor:
        terms.append('drop-in 旁听生')
    if audit:
        terms.append('sit in on 旁听')
    # An old school reference alone does not disambiguate a bare 'quit'
    # after a change of activity or after the student already left.
    enrolled = re.search(r'\b(?:enrolled in|full[ -]time student)\b', context, re.I)
    continuing = re.match(r'(?i)^(?:and |but |so |then )?(?:I|we) (?:finally |eventually )?quit\b', text)
    changed = re.search(r'\b(?:joined|started|began|took up|switched to|moved to)\b', context, re.I)
    if leaving and not changed and (audit or visitor or (enrolled and continuing)):
        terms.append('quit 离开学校')
    return tuple(terms)


def guessed_duration(source, draft):
    """Reject a speculative time unit only in an unfinished translation."""
    number = re.search(r'\b(\d+)$', source)
    if not number or re.search(r'\b(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?)\b', source, re.I):
        return False
    return bool(re.search(r'(?<!\d)' + number[1] + r'\s*(?:秒|分钟|小时|天|周|个月|年)', draft))
