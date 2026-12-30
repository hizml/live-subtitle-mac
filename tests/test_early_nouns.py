"""A high-confidence provisional noun can be translated before a boundary."""
import pytest
from livesub.parakeet import StreamingText


@pytest.mark.parametrize('group,tail', [
    (['▁next', '▁mo', 'nth'], 'month'),
    (['▁first', '▁wee', 'k'], 'week'),
    (['▁a', '▁y', 'ear'], 'year'),
    (['▁an', '▁ev', 'ent'], 'event'),
    (['▁the', '▁st', 'ud', 'ent'], 'student'),
])
def test_preview_can_move_ahead_without_committing(group, tail):
    s = StreamingText()
    s.push(['▁We', '▁discuss', *group], 1., .0)
    assert not s.push([], 1.04, .0)[1].endswith(tail)
    done, preview = s.push([], 1.12, .0)
    assert not done and preview.endswith(tail)
    assert s.push([], 4., 3.)[0] == [preview]


@pytest.mark.parametrize('last,unit,send', [
    ('first', 'week', True), ('next', 'month', True),
    ('two', 'weeks', True), ('a', 'year', True),
    ('first', 'class', False), ('one', 'wee', False),
])
def test_follow_cadence_after_a_time_phrase(monkeypatch, last, unit, send):
    from livesub.parakeet import Parakeet
    from test_stable_preview import build
    from test_pipeline import wait_until
    import time

    p = build(monkeypatch)
    p.asr = object.__new__(Parakeet)
    base = 'We have been thinking about the ' + last
    p._mt_committed = (p._gen, 1, p._pend_gen, p.args.to, base)
    p._preview_at = time.monotonic() - .25
    p._follow(base + ' ' + unit)
    assert wait_until(lambda: p._inflight is None)
    assert p.mt.calls == ([base + ' ' + unit] if send else [])


def test_suffix_inside_a_longer_piece_is_not_a_complete_noun():
    s = StreamingText()
    s.push(['▁They', '▁teach', '▁se', 'vent'], 1., 0.)
    assert s.push([], 1.12, 0.) == ([], 'They teach')
    s.push(['h', '▁grade'], 1.16, 0.)
    assert s.push([], 4., 3.)[0] == ['They teach seventh grade']
