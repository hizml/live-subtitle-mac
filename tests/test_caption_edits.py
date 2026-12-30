"""Real display slots driven by a virtual clock. Tests cover speech followed by corrections."""

import pytest

from livesub.slots import DisplaySlots

TICK = .04

T0 = 10.0

DWELL = DisplaySlots().min_dwell_sec

INTERIOR_SHORT = .58

EPS = 1e-9


def within(t, lo, hi):
    """t in [lo, hi] on the tick grid, tolerant of that float hair."""
    return lo - EPS <= t <= hi + EPS


class Screen:
    """Movie-mode screen on a virtual clock. ``at()`` is exactly one repaint."""

    def __init__(self):
        self.s = DisplaySlots()
        self.paints = []        # (now, cz) every time the current line changes
        self.last = None

    def pen(self, seq, text, gen):
        self.s.feed('pen', seq, text, gen)

    def draft(self, seq, gen, zh):
        self.s.feed('pzh', seq, gen, zh)

    def final_en(self, seq, text):
        self.s.feed('fen', seq, text)

    def final_zh(self, seq, zh):
        self.s.feed('fzh', seq, '', zh)

    def ready(self, seq, en, zh, gen):
        """A finished sentence waiting in its slot (English and Chinese final)."""
        self.pen(seq, en, gen)
        self.draft(seq, gen, zh)
        self.final_en(seq, en + '.')
        self.final_zh(seq, zh)

    def at(self, now):
        self.s.advance(now=now, movie=True)
        cz = self.s.lines()['cz']
        if cz != self.last:
            self.paints.append((round(now, 6), cz))
            self.last = cz
        return cz

    def drive(self, first, last):
        """Repaint on every tick in [first, last]; return {tick: cz}."""
        ticks = int(round((last - first) / TICK))
        return {round(first + i * TICK, 6): self.at(first + i * TICK) for i in range(ticks + 1)}

    def texts(self):
        return [cz for _, cz in self.paints]

    def first_tick(self, seen, text):
        """First grid tick in ``seen`` (from drive) whose line is ``text``."""
        return min(t for t, cz in seen.items() if cz == text)


def show(src, zh, gen=1, seq=1, now=T0):
    sc = Screen()
    sc.pen(seq, src, gen)
    sc.draft(seq, gen, zh)
    sc.at(now)
    return sc


@pytest.mark.parametrize('draft', ['新', '……', '我们计划好了路线'])
def test_first_text_paints_on_the_same_tick(draft):
    assert show('New', draft).at(T0) == draft


def test_placeholder_only_first_draft_never_holds_the_real_text():
    sc = show('New', '……')
    sc.pen(1, 'New York', 1)
    sc.draft(1, 1, '纽约')
    assert sc.at(T0 + TICK) == '纽约'
    assert sc.texts() == ['……', '纽约']


def test_latest_draft_wins_before_the_first_paint():
    sc = Screen()
    sc.pen(1, 'New', 1)
    sc.draft(1, 1, '新')
    sc.draft(1, 1, '纽约')
    assert sc.at(T0) == '纽约'
    assert sc.paints == [(T0, '纽约')]


def test_dwell_runs_from_first_paint_not_from_queue_time():
    sc = Screen()
    sc.ready(1, 'One', '一', 1)
    sc.ready(2, 'Two', '二', 2)
    sc.ready(3, 'Three', '三', 3)            # backlog: all three queued before any paint
    seen = sc.drive(T0, T0 + 3 * DWELL)
    assert seen[T0] == '一'
    assert seen[T0 + DWELL - TICK] == '一'
    roll1, roll2 = sc.first_tick(seen, '二'), sc.first_tick(seen, '三')
    assert within(roll1, T0 + DWELL, T0 + DWELL + TICK)   # one dwell after first paint
    # Two's own dwell starts at the roll tick, not at its queue time (T0).
    assert within(roll2, roll1 + DWELL, roll1 + DWELL + TICK)
    assert seen[roll2 - TICK] == '二'
    assert sc.texts() == ['一', '二', '三']

ROUTE = '我们计划好了路线'

REWRITES = [
    ('We planned the route together', '路线已经计划好了'),
    ('We planned the route together today', '我们已把路线计划好'),
    ('We planned the route together today too', '我们今天把路线计划好了'),
]


def test_rapid_conflicting_rewrites_release_only_the_latest_on_a_fixed_clock():
    sc = show('We planned the route', ROUTE)
    now = T0
    for src, zh in REWRITES:
        now += TICK
        sc.pen(1, src, 1)
        sc.draft(1, 1, zh)
        assert sc.at(now) == ROUTE              # no intermediate ever flashes
    last = REWRITES[-1][1]
    held_until = T0 + max(DisplaySlots.REWRITE_GAP, DisplaySlots.SUBSTITUTION_GAP, INTERIOR_SHORT)
    seen = sc.drive(now + TICK, held_until + TICK)
    assert set(seen.values()) == {ROUTE, last}
    released = sc.first_tick(seen, last)
    assert held_until <= released < held_until + TICK
    # The hold is measured from the last *visible* change: the last draft
    # arrived at now = T0 + 3*TICK, a restarting clock would release later.
    assert released < now + INTERIOR_SHORT
    assert sc.texts() == [ROUTE, last]


def test_conflicting_rewrite_waited_for_the_substitution_gap_then_released():
    """8 visible chars, source grew by words: .36 > REWRITE_GAP applies."""
    sc = show('We planned the route', ROUTE)
    sc.pen(1, 'We planned the route together', 1)
    sc.draft(1, 1, '路线已经计划好了')
    assert sc.at(T0 + TICK) == ROUTE
    assert sc.at(T0 + DisplaySlots.REWRITE_GAP + TICK) == ROUTE
    assert sc.at(T0 + DisplaySlots.SUBSTITUTION_GAP + TICK) == '路线已经计划好了'

BOOKED = '我们订了2个房间和3张桌子'

BOOKED_SRC = 'We booked 2 rooms and 3 tables'

CORRECTIONS = [
    # (new Chinese, source suffix) -- all conflicting rewrites of BOOKED
    ('我们订了2个房间和4张桌子', ' and a sofa'),               # corrected quantity
    ('我们只订了2个房间', ' and a sofa'),                      # a quantity disappears
    ('我们订了2个房间和3张桌子，沙发另算', ' but not a sofa'),  # reversal in new words only
]


def correct(zh, suffix, when):
    sc = show(BOOKED_SRC, BOOKED)
    sc.pen(1, BOOKED_SRC + suffix, 1)
    sc.draft(1, 1, zh)
    return sc, sc.at(when)


@pytest.mark.parametrize('zh,suffix', CORRECTIONS, ids=['number', 'omission', 'neg-word'])
def test_corrections_are_not_held_by_the_reading_intervals(zh, suffix):
    """Without the guard this interior rewrite would wait INTERIOR_SHORT (.58)."""
    sc, cz = correct(zh, suffix, T0 + DisplaySlots.REWRITE_GAP + TICK)
    assert cz == zh
    assert sc.texts() == [BOOKED, zh]


def test_number_correction_is_not_held():
    zh, suffix = CORRECTIONS[0]
    _, cz = correct(zh, suffix, T0 + 2 * TICK)
    assert cz == zh


def test_new_generation_paints_at_once_and_stale_drafts_are_dropped():
    sc = show('We planned the route', ROUTE)
    sc.pen(1, 'So we', 2)                   # recognizer restarted the sentence
    sc.draft(1, 1, '过期的草稿')              # previous generation, late
    assert sc.at(T0 + TICK) == ''
    sc.draft(1, 2, '所以我们')
    assert sc.at(T0 + 2 * TICK) == '所以我们'  # first text of the new generation: no hold
    assert '过期的草稿' not in sc.texts()


def test_stale_draft_cannot_clobber_a_held_rewrite():
    sc = show('We planned the route', ROUTE)
    sc.pen(1, 'We planned the route together', 1)
    sc.draft(1, 1, '路线已经计划好了')         # conflicting, held
    sc.draft(1, 0, '过期的草稿')               # wrong generation
    assert sc.at(T0 + TICK) == ROUTE
    assert sc.at(T0 + DisplaySlots.REWRITE_GAP + TICK) == ROUTE   # hold not cut short
    assert sc.at(T0 + DisplaySlots.SUBSTITUTION_GAP + TICK) == '路线已经计划好了'
    assert '过期的草稿' not in sc.texts()


def test_sentence_split_drops_the_held_rewrite_and_keeps_the_visible_line():
    sc = show('We planned the route', ROUTE)
    sc.pen(1, 'We planned the route together', 1)
    sc.draft(1, 1, '路线已经计划好了')         # conflicting, held
    sc.final_en(1, 'Together.')                # recognizer moved the tail to the next sentence
    assert sc.at(T0 + TICK) == ROUTE
    assert sc.at(T0 + DWELL) == ROUTE
    assert '路线已经计划好了' not in sc.texts()


def test_final_never_waits_for_a_held_rewrite():
    sc = show('We planned the route', ROUTE)
    sc.pen(1, 'We planned the route together', 1)
    sc.draft(1, 1, '路线已经计划好了')         # held
    assert sc.at(T0 + TICK) == ROUTE
    sc.final_en(1, 'We planned the route together.')
    sc.final_zh(1, '我们计划好了路线，一起出发')
    assert sc.at(T0 + 2 * TICK) == '我们计划好了路线，一起出发'
    assert '路线已经计划好了' not in sc.texts()


def test_final_that_only_adds_a_period_does_not_restart_the_dwell():
    sc = show('We planned the route', ROUTE)
    sc.ready(2, 'Then', '然后', 2)
    sc.final_en(1, 'We planned the route.')
    sc.at(T0 + TICK)
    sc.final_zh(1, ROUTE + '。')
    assert sc.at(T0 + DWELL - TICK) == ROUTE + '。'
    assert sc.at(T0 + DWELL + TICK) == '然后'


def test_a_differing_final_gets_its_own_dwell():
    sc = show('We planned the route', ROUTE)
    sc.ready(2, 'Then', '然后', 2)
    sc.final_en(1, 'We planned the route.')
    sc.at(T0 + DWELL - 4 * TICK)              # waiting for the final translation
    final = '我们计划好了这条路线'
    sc.final_zh(1, final)
    seen = sc.drive(T0 + DWELL - 3 * TICK, T0 + 3 * DWELL)
    painted, rolled = sc.first_tick(seen, final), sc.first_tick(seen, '然后')
    assert within(rolled, painted + DWELL, painted + DWELL + TICK)   # own dwell after painting
    assert sc.texts() == [ROUTE, final, '然后']

LONG = ('We discussed the travel plans together last night',
        '我们昨天晚上一起讨论了旅行的计划')

REWRITE = '昨晚我们一起讨论了旅行计划的事'


def test_interior_rewrite_of_an_open_long_sentence_is_held_one_reading_interval():
    src, zh = LONG
    sc = show(src, zh)
    sc.pen(1, src + ' anyway', 1)
    sc.draft(1, 1, REWRITE)
    seen = sc.drive(T0 + TICK, T0 + DisplaySlots.INTERIOR_GAP + 3 * TICK)
    released = sc.first_tick(seen, REWRITE)
    assert T0 + DisplaySlots.INTERIOR_GAP <= released < T0 + DisplaySlots.INTERIOR_GAP + TICK
    assert seen[released - TICK] == zh
    assert sc.texts() == [zh, REWRITE]

LOW_INFO = [
    # (source 1, draft 1, source 2, complete noun phrase)
    ('New', '新', 'New York', '纽约'),
    ('The', '这', 'The president', '总统'),
    ('Mr', '先生', 'Mr President', '总统先生'),
]


@pytest.mark.parametrize('src1,d1,src2,d2', LOW_INFO, ids=['1char', 'pronoun', 'title'])
def test_complete_phrase_arriving_within_a_tick_is_on_screen_by_the_next_tick(src1, d1, src2, d2):
    sc = Screen()
    sc.pen(1, src1, 1)
    sc.draft(1, 1, d1)
    assert sc.at(T0) == d1
    sc.pen(1, src2, 1)
    sc.draft(1, 1, d2)
    assert sc.at(T0 + TICK) == d2


def test_a_one_hop_retraction_gets_its_own_grace_after_the_other_gaps():
    """Retraction (a prefix of the visible line) arriving once the substitution
    gap has already elapsed: only RETRACTION_GRACE keeps it off the screen."""
    sc = show('We planned the route', ROUTE)
    sc.pen(1, 'We planned the route together', 1)
    sc.at(T0 + DisplaySlots.SUBSTITUTION_GAP + TICK)
    sc.draft(1, 1, ROUTE[:-3])
    first_seen = T0 + DisplaySlots.SUBSTITUTION_GAP + 2 * TICK
    assert sc.at(first_seen) == ROUTE
    assert sc.at(first_seen + DisplaySlots.RETRACTION_GRACE - TICK) == ROUTE
    assert sc.at(first_seen + DisplaySlots.RETRACTION_GRACE + TICK) == ROUTE[:-3]


def test_a_low_information_change_waits_an_unfinished_grace_from_when_it_is_seen():
    """Interior rewrite that is barely longer than the visible line (<= +1):
    UNFINISHED_GRACE runs from the first repaint that sees it, so it can be
    superseded on the next hop; seen late, it outlasts INTERIOR_GAP."""
    src, zh = LONG
    sc = show(src, zh)
    sc.pen(1, src + ' anyway', 1)
    sc.drive(T0 + TICK, T0 + 12 * TICK)            # source grew, no Chinese yet
    sc.draft(1, 1, REWRITE)                    # 15 chars vs 16 visible
    first_seen = T0 + 13 * TICK
    assert sc.at(first_seen) == zh
    seen = sc.drive(first_seen + TICK, T0 + 25 * TICK)
    released = sc.first_tick(seen, REWRITE)
    assert within(released, first_seen + DisplaySlots.UNFINISHED_GRACE,
                  first_seen + DisplaySlots.UNFINISHED_GRACE + TICK)
    assert seen[released - TICK] == zh


def test_transient_loss_of_a_number_does_not_bypass_edit_gap():
    sc, cz = correct('我们只订了2个房间', ' and', T0 + TICK)
    assert cz == BOOKED
    sc.draft(1, 1, BOOKED)
    assert sc.at(T0 + .4) == BOOKED
    assert sc.texts() == [BOOKED]


def test_unfinished_placeholder_can_yield_to_its_noun():
    sc = show('Now when the average', '现在，当一个')
    sc.pen(1, 'Now when the average student', 1)
    sc.draft(1, 1, '现在，当普通的')
    assert sc.at(T0 + .4) == '现在，当一个'
    sc.draft(1, 1, '现在，当一名普通学生')
    assert sc.at(T0 + .44) == '现在，当一名普通学生'


def test_complete_noun_phrase_does_not_start_another_timer():
    sc = show('They have access to the same', '他们有机会接触到同样的')
    sc.pen(1, 'They have access to the same talent', 1)
    sc.draft(1, 1, '他们能够接触到同样的人才')
    assert sc.at(T0 + .40) == '他们能够接触到同样的人才'
