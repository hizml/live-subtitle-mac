"""Movie-mode stability for unfinished phrases and punctuation gaps."""

import pytest
from livesub.slots import DisplaySlots


def paint(screen, at, value=None):
    if value is not None:
        screen.feed('pzh', 1, 1, value)
    screen.advance(movie=True, now=10.0 + at)
    return screen.lines()['cz']


def initial(text):
    screen = DisplaySlots()
    source = 'We were very happy to share this news'
    screen.feed('pen', 1, source, 1)
    assert paint(screen, 0, text) == text
    screen.feed('pen', 1, source + ' with them', 1)
    return screen


def test_degree_adverb_is_not_a_change_of_polarity():
    shown = '今天能和大家一起分享这个消息，我无比开心'
    screen = initial(shown)
    assert paint(screen, .40, '今天能和大家一起分享这个消息，给……带来欢乐') == shown
    complete = '今天能和大家一起分享这个消息，给孩子们带来欢乐。'
    assert paint(screen, .56, complete) == complete


def test_real_negative_still_uses_only_the_base_gap():
    shown = '我们相信他对这个项目非常了解'
    screen = initial(shown)
    changed = '我们相信他对这个项目并无了解'
    assert paint(screen, .24, changed) == changed


@pytest.mark.parametrize('end', ['能够', '可以', '打算', '想要'])
def test_modal_does_not_flash_just_before_a_verb(end):
    shown = '我们很高兴'
    screen = initial(shown)
    assert paint(screen, .24, '我很开心' + end) == shown
    assert paint(screen, .40) == shown
    complete = '能和各位分享这个消息，我们很高兴'
    assert paint(screen, .44, complete) == complete


def test_modal_which_stands_alone_is_not_hidden_indefinitely():
    screen = initial('他们很高兴')
    assert paint(screen, .32, '他们说可以') == '他们很高兴'
    assert paint(screen, .56) == '他们说可以'


def test_filling_a_pending_gap_does_not_need_to_display_the_placeholder():
    shown = '我们今天一起与大众分享这个消息，向大家表示感谢'
    screen = initial(shown)
    left = '我们今天一起与大众分享这个消息，祝愿大家'
    right = '……的明天'
    assert paint(screen, .24, left + right) == shown
    assert paint(screen, .32, left + '迎来' + right) == shown
    filled = left + '迎来美好' + right
    assert paint(screen, .40, filled) == filled


def test_a_missing_noun_does_not_replace_a_complete_clause_for_one_tick():
    first = '听到这个消息我非常高兴'
    screen = initial(first)
    assert paint(screen, .52, '为你们的……我听到这个消息非常高兴') == first
    assert paint(screen, .76, '听到你们获奖的消息我非常高兴。') == '听到你们获奖的消息我非常高兴。'
