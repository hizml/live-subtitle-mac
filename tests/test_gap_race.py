"""The last tick before an English noun arrives must not flash an empty gap."""
import pytest

from livesub.slots import DisplaySlots

PREVIOUS = 'Each year we hold an event with everyone in the town'
VISIBLE = '我们每年都与镇上的居民一起举办盛大的活动。'
INCOMPLETE = '我们每年都与镇上的居民一起，从……之中'
EXPANDED = '我们每年都与镇上的居民一起，从最活跃的志愿者……之中'


def frame(s, at, draft=None):
    if draft is not None:
        s.feed('pzh', 1, 1, draft)
    s.advance(movie=True, now=10 + at)
    return s.lines()['cz']


def build():
    s = DisplaySlots()
    s.feed('pen', 1, PREVIOUS, 1)
    assert frame(s, 0, VISIBLE) == VISIBLE
    s.feed('pen', 1, PREVIOUS + ' from one of', 1)
    return s


@pytest.mark.parametrize('gap', [.396, .4, .432, .46])
def test_an_ellipsis_cannot_steal_the_tick_before_new_detail(gap):
    s = build()
    assert frame(s, .41, INCOMPLETE) == VISIBLE
    assert frame(s, .41 + gap) == VISIBLE
    s.feed('pen', 1, PREVIOUS + ' from one of the most active volunteers', 1)
    assert frame(s, .45 + gap, EXPANDED) == EXPANDED


def test_a_shorter_placeholder_cannot_wait_forever():
    s = build()
    frame(s, .4, INCOMPLETE)
    assert frame(s, 1.12) == INCOMPLETE


def test_a_new_final_is_immediate_while_the_gap_is_pending():
    s = build()
    frame(s, .4, INCOMPLETE)
    s.feed('fen', 1, PREVIOUS + '.')
    s.feed('fzh', 1, '', '我们每年都举办活动。')
    assert frame(s, .44) == '我们每年都举办活动。'
