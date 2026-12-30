"""Context must help with student status without leaking into unrelated captions."""

import threading
import time

import pytest

from livesub.terms import guessed_duration, translation_terms
from test_stable_preview import build


PREVIOUS = 'I withdrew from the local university,'
FOLLOWING = 'But stayed on as a drop-in before I finally quit.'
STUDENT = ('drop-in 旁听生', 'quit 离开学校')


@pytest.mark.parametrize('prior, current, expected', [
    (PREVIOUS, FOLLOWING, STUDENT),
    ('After I dropped out of college,', 'I stayed as a drop-in', STUDENT[:1]),
    ('We left school,', 'but sat in on a class.', ('sit in on 旁听',)),
    ('I was enrolled in college.', 'I quit after a year.', STUDENT[1:]),
    ('', 'We wrote an undergraduate thesis.', ('undergraduate thesis 本科毕业论文',)),
    ('', 'My senior thesis,', ('senior thesis 毕业论文',)),
])
def test_fixed_terms_only_with_evidence(prior, current, expected):
    assert translation_terms(current, prior) == expected


@pytest.mark.parametrize('prior, current', [
    ('', FOLLOWING),
    ('I had a job at the college,', FOLLOWING),
    ('I enrolled in school and took a job.', 'I quit after a year.'),
    ('I enrolled in school.', 'I took up running and quit after a year.'),
    ('I enrolled in college and joined a band.', 'I quit after a year.'),
    ('I left college,', 'I quit after a year.'),
    ('We were at a clinic.', 'The patient came as a drop-in.'),
    ("I didn't drop out of college,", FOLLOWING),
    (PREVIOUS, 'I quit smoking.'),
    (PREVIOUS, 'He stayed as a drop-in.'),
    (PREVIOUS, 'I stayed as a drop-in visitor.'),
    (PREVIOUS, 'I worked as a drop-in for six months.'),
    (PREVIOUS, 'I saw a drop in attendance.'),
    (PREVIOUS, 'I was a senior manager.'),
])
def test_context_is_not_a_general_replacement(prior, current):
    assert translation_terms(current, prior) == ()


def test_glossary_is_pinned_to_its_sequence_and_clears_old_prefix(monkeypatch):
    p = build(monkeypatch)
    monkeypatch.setattr(type(p.mt), '__call__', lambda self, text, **opts: (text, opts))
    p._emit(PREVIOUS)
    p._remember_context(2)
    expected = FOLLOWING, {'terms': STUDENT}
    assert p._translate(p.mt, FOLLOWING, 2, prefer='临时', draft='临时工') == expected
    p._emit(FOLLOWING)
    p._emit('Then we moved on to a different subject.')
    assert p._translate(p.mt, FOLLOWING, 2) == expected
    assert p._translate(p.mt, FOLLOWING, 4) == (FOLLOWING, {})
    p.change_target('Japanese')
    assert p._translate(p.mt, 'A senior thesis', 4) == ('A senior thesis', {})
    assert not p._prior_clause


@pytest.mark.parametrize('action', ['cancel', 'timeout', 'restart'])
def test_context_expires_before_sequence_reuse(monkeypatch, action):
    p = build(monkeypatch)
    p._emit(PREVIOUS)
    if action == 'cancel':
        p._remember_context(2)
        p._drop_pending_slot()
    elif action == 'timeout':
        p._prior_clause[2] = PREVIOUS, time.monotonic() - 15
    else:
        p._clear_session()
    p._remember_context(2)
    assert not p._prior_clause.get(2, ('',))[0]


@pytest.mark.parametrize('source, zh, reject', [
    ('We waited for 12', '我们等了12天', True),
    ('We waited for 12', '我们等了12个月', True),
    ('We waited for 12', '我们等了12', False),
    ('We waited for 12 days', '我们等了12天', False),
    ('My age is 12', '我今年12岁', False),
    ('The last 2', '之前的12天', False),
])
def test_numbers_do_not_supply_units(source, zh, reject):
    assert guessed_duration(source, zh) is reject


def test_speculative_unit_cannot_escape_through_stream_or_cache(monkeypatch):
    p = build(monkeypatch)
    text = 'We stayed for 12'
    req = p._gen, 1, p._pend_gen, p.args.to, text
    p._mt_committed = p._preview_source = req
    draft = '我们待了12天'
    p._preview_writer(req)(draft)
    monkeypatch.setattr(type(p.mt), '__call__', lambda *a, **kw: draft)
    p._run_follow(req, threading.Event())
    assert p.ui_q.empty()
    assert 1 not in p._fast_done
    p._preview_source = (*req[:-1], text + ' days')
    p._run_follow(p._preview_source, threading.Event())
    assert p.ui_q.get_nowait()[2] == draft
