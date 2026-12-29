"""Identify internal periods in a streaming view without changing the displayed source."""

# 称谓与几乎总后接名字/数字的缩写（小写比较）。inc/ltd/corp 不收：后接大写时多为真句末。
_TITLES = frozenset(
    'dr mr mrs ms prof rev fr hon pres gov sen gen rep capt col lt sgt maj st mt '
    'vs approx apt dept vol fig ch sec ph'.split())


def _is_letter(tok):
    """单个 ASCII 字母（U / S / a / m / F）；CJK 单字词元不算"""
    return len(tok) == 1 and tok.isascii() and tok.isalpha()


def is_internal_period(v, p, *, partial=False):
    """视图 v 在词元间位置 p 的句点是否句内点；True → 应阻止在此断句。"""
    if not v or p <= 0 or p > len(v['tokens']):
        return False
    toks = v['tokens']
    run = v['runs'][p] if p < len(toks) else v['trailing']
    if '.' not in run or '..' in run or any(c in run for c in '?!;；！？'):
        return False
    prev = toks[p - 1]
    nxt = toks[p] if p < len(toks) else ''

    if run == '.' and nxt:
        if prev[-1].isdigit() and nxt[0].isdigit():
            return True
        if prev.isascii() and nxt.isascii() and nxt[0].isalpha():
            return True  # domain, dotted initial, or file extension
    if prev.lower() in _TITLES:
        return True
    if not _is_letter(prev):
        return prev.lower() in ('etc', 'inc', 'ltd', 'corp') and nxt[:1].islower()
    before = toks[p - 2] if p >= 2 else ''
    dotted = v['runs'][p - 1] == '.' and (_is_letter(before) or before.lower() == 'ph')
    if dotted:
        pair = (before + prev).lower()
        # A streaming tokenizer may have supplied just the first subword.
        def matches(names):
            return nxt in names or (partial and bool(nxt) and any(s.startswith(nxt) for s in names))

        if pair in ('us', 'uk', 'un') and matches({
                'Army', 'Navy', 'Air', 'Department', 'State', 'Supreme',
                'Congress', 'Senate', 'House', 'President', 'Security', 'Embassy'}):
            return True
        if pair in ('am', 'pm') and matches({
                'Eastern', 'Central', 'Pacific', 'Mountain', 'UTC', 'GMT', 'EST',
                'PST', 'CST', 'MST', 'EDT', 'PDT', 'CDT', 'MDT'}):
            return True
        return nxt[:1].islower() or not nxt
    if not nxt:
        return p > 1  # Keep a partial initial like "The U." provisional.
    return nxt[0].isupper() and len(before) > 1 and before[:1].isupper()
