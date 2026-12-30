"""Movie mode need not flash speculative book titles or open classifiers."""

from livesub.slots import DisplaySlots


def paint(screen, elapsed, *, en=None, zh=None):
    if en is not None:
        screen.feed('pen', 1, en, 1)
    if zh is not None:
        screen.feed('pzh', 1, 1, zh)
    screen.advance(movie=True, now=10. + elapsed)
    return screen.lines()['cz']


SOURCE = 'Next I found her 25-page'
START = '然后我找到了她那25页的'


def start():
    screen = DisplaySlots()
    assert paint(screen, 0., en=SOURCE, zh=START) == START
    return screen


def test_unquoted_modifier_gives_way_to_the_missing_noun_without_a_second_hold():
    screen = start()
    assert paint(screen, .76, en=SOURCE + ' annual', zh=START + '《年度') == START
    assert paint(screen, .80, zh=START + '《年度》') == START
    report = '之后我找到了她那份25页的年度报告'
    assert paint(screen, 1.20, en=SOURCE + ' annual report', zh=report) == report


def test_a_short_title_cannot_keep_extending_its_own_timer():
    screen = start()
    assert paint(screen, .8, en=SOURCE + ' winter', zh=START + '《冬') == START
    title = START + '《冬天》'
    assert paint(screen, 1.2, zh=title) == START
    assert paint(screen, 1.48) == title


def test_explicit_source_title_remains_immediate():
    screen = start()
    title = START + '《冬天》'
    assert paint(screen, .8, en=SOURCE + ' “Winter”', zh=title) == title


def test_title_hold_does_not_delay_final():
    screen = start()
    title = START + '《冬天》'
    assert paint(screen, .8, en=SOURCE + ' winter', zh=title) == START
    screen.feed('fen', 1, SOURCE + ' winter.')
    screen.feed('fzh', 1, '', title + '。')
    assert paint(screen, .84) == title + '。'


def test_separate_classifier_after_comma_does_not_flash_before_noun():
    screen = DisplaySlots()
    en = SOURCE + ' annual report'
    base = '之后我找到了她那份25页的年度报告'
    assert paint(screen, 0., en=en, zh=base) == base
    partial = '然后我发现了她25页的年报，一份'
    assert paint(screen, .8, en=en + ', a', zh=partial) == base
    updated = '我找到她写的25页年报，一份财务报告'
    assert paint(screen, 1., en=en + ', a financial report', zh=updated) == updated


def test_separate_classifier_does_not_delay_an_updated_quantity():
    screen = DisplaySlots()
    en = SOURCE + ' annual report'
    base = '之后我找到了她那份25页的年度报告'
    assert paint(screen, 0., en=en, zh=base) == base
    partial = '然后我发现了她24页的年报，一份'
    assert paint(screen, .04, en=en + ', a', zh=partial) == partial
