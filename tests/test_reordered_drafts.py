"""Reading intervals for reordered, unfinished drafts at a 40 ms UI tick.

Each case drives one sentence slot the way the pipeline would: `pen` grows
the English in place, `pzh` carries every retranslation under the same
generation code, `fen`/`fzh` freeze it. Sentences are invented; no audio,
logs or clocks other than the simulated one are read.
"""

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

    def ticks_until(self, text, since=0):
        return self.painted.index(text, since) - since


def real_chars(line):
    return len(line.replace('…', ''))


MEETING = 'He presented the new plan at the meeting'
COMPLETE = '他在会议上介绍了新计划'
UNFINISHED = '关于新计划，他在……'
FULLER = '关于新计划，他在会议上做了介绍'


def settled(source=MEETING, text=COMPLETE):
    rig = Rig(source, text)
    rig.tick(16)                     # every hold measured from the last change has run out
    return rig


def test_a_reordered_ellipsis_draft_never_flashes_before_a_fuller_phrase():
    rig = settled()
    rig.translate(UNFINISHED)
    rig.tick(6)                      # .24 s and the missing verb has not arrived
    rig.translate(FULLER)
    assert rig.tick() == FULLER
    assert not any('…' in line for line in rig.painted)


def test_consecutive_reorders_do_not_strip_the_complete_phrase():
    burst = ['为了介绍新计划，他在会议上……',
             '为了介绍新计划，他在会议室……',
             '为了介绍新计划……']
    full = '为了介绍新计划，他在会议上做了说明'
    rig = settled(MEETING + ' in detail')
    mark = len(rig.painted)
    for draft in burst:
        rig.translate(draft)
        rig.tick()
    rig.tick(3)
    rig.translate(full)
    assert rig.tick() == full
    assert not any('…' in line for line in rig.painted[mark:])
    assert min(map(real_chars, rig.painted[mark:])) >= real_chars(COMPLETE) - 2


def test_negation_in_the_replacement_skips_the_ellipsis_hold():
    denied = '他没有在会议上介绍新计划'
    rig = settled()
    rig.translate(UNFINISHED)
    rig.tick(2)
    rig.translate(denied)
    assert rig.tick() == denied
    rig.translate(COMPLETE)          # negation withdrawn again
    mark = len(rig.painted)
    rig.tick(8)
    assert rig.ticks_until(COMPLETE, mark) <= 6


def test_number_correction_skips_the_ellipsis_hold():
    rig = settled('The meeting lasted 45 minutes', '会议持续了45分钟')
    rig.translate('持续了45分钟的会议……')
    rig.tick(2)
    rig.translate('会议持续了54分钟')
    assert rig.tick() == '会议持续了54分钟'
    rig = settled('The meeting lasted forty five minutes', '会议持续了四十五分钟')
    rig.translate('会议持续了五十四分钟')
    assert rig.tick() == '会议持续了五十四分钟'


def test_a_normal_append_paints_at_once_behind_the_ellipsis_hold():
    rig = Rig(MEETING, '他在会议上介绍了')
    rig.translate(UNFINISHED)
    assert rig.tick() == '他在会议上介绍了'
    rig.translate(COMPLETE)
    assert rig.tick() == COMPLETE


def test_final_translation_shows_at_once_behind_the_ellipsis_hold():
    final = '他在会上介绍了新的计划。'
    rig = settled()
    rig.translate(UNFINISHED)
    assert rig.tick(3) == COMPLETE
    rig.final(MEETING + '.', final)
    assert rig.tick() == final
    rig.translate('迟到的跟译')
    assert rig.tick() == final


def test_an_ordinary_word_containing_bie_is_not_a_negation():
    first = '他们介绍了各自的工作'
    revised = '他们分别介绍了各自的工作'
    rig = Rig('They presented their own work', first)
    rig.tick(5)                      # past the base .22 s coalescing gap
    rig.translate(revised)
    assert rig.tick() == first
    rig.tick(20)
    assert rig.ticks_until(revised) <= 15
