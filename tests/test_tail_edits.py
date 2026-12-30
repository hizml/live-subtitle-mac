"""Reading intervals for conflicting edits after a long unchanged prefix."""

import pytest

from livesub.slots import DisplaySlots


SOURCE = 'We saw something interesting in the library lobby'
PREFIX = '我们在图书馆大厅看到了'
VISIBLE = PREFIX + '一个展览'
START = 20.0


def paint(screen, seconds, text=None):
    if text is not None:
        screen.feed('pzh', 1, 1, text)
    screen.advance(now=START + seconds, movie=True)
    return screen.lines()['cz']


def initial(text=VISIBLE):
    screen = DisplaySlots()
    screen.feed('pen', 1, SOURCE, 1)
    assert paint(screen, 0, text) == text
    screen.feed('pen', 1, SOURCE + ' last week', 1)
    return screen


@pytest.mark.parametrize('fragment', [
    '介绍城市建筑发展史的一本',
    '讲解了……如何保护古建筑的小册子',
])
def test_an_unfinished_tail_does_not_flash_before_its_noun(fragment):
    screen = initial()
    assert paint(screen, .24, PREFIX + fragment) == VISIBLE
    assert paint(screen, .40) == VISIBLE
    complete = PREFIX + '一本介绍古建筑保护方法的新书。'
    assert paint(screen, .44, complete) == complete
    assert paint(screen, .80) == complete


def test_new_placeholder_cannot_keep_resetting_its_own_timer():
    screen = initial()
    assert paint(screen, .24, PREFIX + '介绍建筑工程发展史的一本') == VISIBLE
    latest = PREFIX + '介绍各地建筑发展史的一份'
    assert paint(screen, .52, latest) == VISIBLE
    assert paint(screen, .68) == latest


def test_a_real_append_replaces_a_pending_edit_on_the_same_tick():
    screen = initial()
    assert paint(screen, .32, PREFIX + '介绍世界历史故事的一种') == VISIBLE
    assert paint(screen, .36, VISIBLE + '和一本书') == VISIBLE + '和一本书'


def test_changing_only_the_inner_placeholder_is_not_a_completion():
    first = PREFIX + '2份有关……的历史资料'
    screen = initial(first)
    assert paint(screen, .40, PREFIX + '2份有关建筑……的历史资料') == first
    complete = PREFIX + '2份有关建筑设计的历史资料'
    assert paint(screen, .44, complete) == complete


def test_final_bypasses_long_placeholder_hold():
    screen = initial()
    assert paint(screen, .24, PREFIX + '介绍古典音乐发展史的一本') == VISIBLE
    screen.feed('fen', 1, SOURCE + ' last week.')
    final = PREFIX + '一张海报。'
    screen.feed('fzh', 1, '', final)
    assert paint(screen, .28) == final


def test_corrected_amount_bypasses_long_prefix_hold():
    screen = initial(PREFIX + '12个展览')
    corrected = PREFIX + '21个展览'
    assert paint(screen, .04, corrected) == corrected


def test_long_conflicting_substitutions_are_coalesced_without_new_timers():
    screen = initial()
    first = PREFIX + '一些有关古建筑的海报'
    second = PREFIX + '有关古建筑保护工作的海报'
    assert paint(screen, .24, first) == VISIBLE
    assert paint(screen, .32, second) == VISIBLE
    assert paint(screen, .40) == second


def test_a_cut_does_not_borrow_an_expiring_substitution_timer():
    screen = initial('我们的数学老师每周都会准备测验和考试')
    original = screen.lines()['cz']
    assert paint(screen, .04, '我们的数学老师每周都会编写测验和试题') == original
    assert paint(screen, .36, original[:-2]) == original
    assert paint(screen, .44) == original
    restored = original[:-2] + '习题'
    assert paint(screen, .48, restored) == restored


def test_complete_emphatic_clause_can_end_with_de():
    screen = initial()
    complete = PREFIX + '一幅油画，是去年新买的'
    assert paint(screen, 1.04, complete) == complete


def test_reverting_a_pending_edit_does_not_restart_its_timer():
    visible = '老师做了测验和测试'
    revised = '老师出了测验和考题'
    screen = initial(visible)
    assert paint(screen, .04, revised) == visible
    assert paint(screen, .08, visible) == visible
    assert paint(screen, .24, revised) == visible
    assert paint(screen, .60) == revised


def test_a_distant_cut_after_a_reverted_draft_gets_a_fresh_grace_period():
    screen = initial()
    assert paint(screen, .04, VISIBLE[:-2]) == VISIBLE
    assert paint(screen, .08, VISIBLE) == VISIBLE
    assert paint(screen, .64) == VISIBLE
    assert paint(screen, 1.2, VISIBLE[:-3]) == VISIBLE
    assert paint(screen, 1.4) == VISIBLE[:-3]


def test_several_words_filling_a_gap_keep_the_ordinary_reading_interval():
    original = PREFIX + '与……相关的资料'
    screen = initial(original)
    updated = PREFIX + '与建筑设计……相关的资料'
    assert paint(screen, .12, updated) == original
    assert paint(screen, .40) == updated
