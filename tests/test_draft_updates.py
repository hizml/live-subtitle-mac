"""Reordering, incomplete translations and corrections at a 40 ms UI tick."""

import pytest

from livesub.slots import DisplaySlots

TICK = .04
START = 20.0


class Rig:
    def __init__(self, source='', text=None):
        self.screen = DisplaySlots()
        self.now = START
        self.painted = []
        if source:
            self.hear(source)
        if text is not None:
            self.translate(text)
            self.tick()

    def hear(self, source):
        self.screen.feed('pen', 1, source, 1)

    def translate(self, text):
        self.screen.feed('pzh', 1, 1, text)

    def final(self, source, text):
        self.screen.feed('fen', 1, source)
        self.screen.feed('fzh', 1, '', text)

    def tick(self, count=1):
        for _ in range(count):
            self.now += TICK
            self.screen.advance(now=self.now, movie=True)
            self.painted.append(self.screen.lines()['cz'])
        return self.painted[-1]

    def repaints(self, since=0):
        return sum(b != a for a, b in zip(self.painted[since:], self.painted[since + 1:]))

    def ticks_until(self, text, since=0):
        return self.painted.index(text, since) - since


REORDERS = [
    ('He left early', '他很早就离开了'),
    ('He left early today', '今天他很早就离开了'),
    ('He left early this morning', '今天早上他很早就离开了'),
    ('He left early this morning because', '因为要赶车他今天早上很早就离开了'),
    ('He left early this morning because he', '因为他要赶车今天早上很早就离开了'),
    ('He left early this morning because he missed', '因为他错过了班车他今天早上很早就离开了'),
]


def test_short_sentence_reorders_are_coalesced_while_english_keeps_growing():
    rig = Rig('He left', '他离开了')
    for source, draft in REORDERS:
        rig.hear(source)
        rig.translate(draft)
        rig.tick()
    assert rig.repaints() <= 3
    latest = REORDERS[-1][1]
    mark = len(rig.painted)
    rig.tick(25)
    assert rig.painted[-1] == latest
    assert rig.ticks_until(latest, mark) <= 20


@pytest.mark.parametrize('source', [
    'We saw a small exhibition just now',
    'We saw a small exhibition',
])
def test_ellipsis_half_sentence_between_two_translations_never_shows(source):
    rig = Rig(source, '我们看到了一个小展览')
    rig.tick(16)
    rig.translate('我们看到了……')
    rig.tick(7)
    rig.translate('我们看到了一个新展览')
    assert rig.tick() == '我们看到了一个新展览'
    assert not any('…' in line for line in rig.painted)


def test_a_numbered_title_expanding_into_a_name_waits_at_most_one_interval():
    rig = Rig('Her favourite novel is 19', '她最喜欢的小说是《19')
    rig.hear('Her favourite novel is 1984')
    rig.translate('她最喜欢的小说是《1984》')
    assert rig.tick() == '她最喜欢的小说是《1984》'
    rig.hear('Her favourite novel is 1984 by Orwell')
    expanded = '她最喜欢的小说是奥威尔的《1984》'
    rig.translate(expanded)
    rig.tick(10)
    assert rig.ticks_until(expanded) <= 9


def test_number_correction_paints_at_once_behind_a_pending_rewrite():
    rig = Rig('The ticket costs 15 dollars', '票价是15美元')
    rig.translate('门票价格为15美元')
    assert rig.tick() == '票价是15美元'
    rig.translate('票价是50美元')
    assert rig.tick() == '票价是50美元'
    rig = Rig('The ticket costs fifteen dollars', '票价是十五美元')
    rig.translate('票价是五十美元')
    assert rig.tick() == '票价是五十美元'


def test_negation_replaces_a_pending_rewrite_within_the_base_gap():
    first = '他明天来北京'
    denied = '他明天不来北京'
    rig = Rig('He will come tomorrow', first)
    rig.translate('他明天要到北京去')
    assert rig.tick() == first
    rig.translate(denied)
    mark = len(rig.painted)
    rig.tick(8)
    assert rig.ticks_until(denied, mark) <= 4
    rig.translate(first)
    mark = len(rig.painted)
    rig.tick(8)
    assert rig.ticks_until(first, mark) <= 6


def test_an_ordinary_word_containing_bie_is_not_a_negation():
    first = '这对我们来说是个好消息'
    revised = '这对我们来说是个特别好的消息'
    rig = Rig('This is good news for us', first)
    rig.tick(6)
    rig.translate(revised)
    assert rig.tick() == first
    rig.tick(20)
    assert rig.ticks_until(revised) <= 15


def test_final_translation_is_never_held_by_a_reading_interval():
    shown = '我们在大厅看到了一些有趣的东西'
    rig = Rig('We saw something interesting in the lobby', shown)
    rig.tick(16)
    rig.translate('我们在大厅看到了……')
    rig.tick()
    rig.translate('我们在大厅看到了一个展览的')
    assert rig.tick(3) == shown
    final = '上周我们在大厅看到了一个展览。'
    rig.final('We saw something interesting in the lobby last week.', final)
    assert rig.tick() == final
    rig.translate('迟到的跟译')
    assert rig.tick() == final
