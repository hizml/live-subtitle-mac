"""A fuller provisional translation should not wait for a cosmetic edit."""
import pytest

from livesub.slots import DisplaySlots

SRC = 'The next few days will be the right time to plan'
OLD = '接下来几天将是制定计划的合适时机'
NEW = '接下来几天将是规划冬季行程的合适时机。'


def frame(slots, at, zh=None):
    if zh:
        slots.feed('pzh', 1, 1, zh)
    slots.advance(now=at, movie=True)
    return slots.lines()['cz']


def caption():
    slots = DisplaySlots()
    slots.feed('pen', 1, SRC, 1)
    assert frame(slots, 1., OLD) == OLD
    slots.feed('pen', 1, SRC + ' the winter trip', 1)
    return slots


def test_more_specific_preview_keeps_one_reading_interval_and_is_still_revisable():
    s = caption()
    assert frame(s, 1.12, NEW) == OLD
    assert frame(s, 1.42) == NEW
    assert not s.slots[1].get('zh_final')
    s.feed('fen', 1, SRC + ' the winter trip.', '')
    s.feed('fzh', 1, '', '接下来几天正适合规划冬季旅行。')
    assert frame(s, 1.43) == '接下来几天正适合规划冬季旅行。'


@pytest.mark.parametrize('draft', [
    NEW[:-1], NEW.replace('冬季', '……'), NEW.replace('冬季', ''),
    NEW.replace('冬季', '...'),
])
def test_incomplete_or_cosmetic_rewrite_keeps_original_interval(draft):
    s = caption()
    assert frame(s, 1.42, draft) == OLD
    assert frame(s, 1.88) == draft
