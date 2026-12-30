"""Retention must not turn a real correction into a forced prefix."""
import pytest

from livesub.engines import _PrefixPreference
from livesub.pipeline import Pipeline
from livesub.slots import DisplaySlots


SOURCE = 'We planned the route'
ZH = '我们计划好了路线'


def test_hint_only_covers_start_of_a_growing_sentence():
    assert Pipeline._preferred_prefix((SOURCE, ZH + '。'), SOURCE + ' together') == ZH[:-3]


@pytest.mark.parametrize('suffix', [
    '', 's beyond the city', ' together.', ' together?', ' but stopped', ' not once',
    ' without a map', ' 20 times', " didn't we", ' instead of waiting',
])
def test_no_preference_on_corrections_and_risky_endings(suffix):
    assert Pipeline._preferred_prefix((SOURCE, ZH), SOURCE + suffix) is None


@pytest.mark.parametrize('zh', ['我们', '我们正在想……新的路线', 'The route was ready', '我们计划好了2条路线'])
def test_no_bias_for_incomplete_or_unrelated_preview(zh):
    assert Pipeline._preferred_prefix((SOURCE, zh), SOURCE + ' together') is None


class Scores:
    """Minimal stand-in for MLX indexed addition, no MLX dependency."""
    @property
    def at(self):
        return self

    def __getitem__(self, index):
        self.index = index
        return self

    def add(self, weight):
        return self.index, float(weight)


def test_disagreement_disables_hints_for_the_rest_of_the_request():
    pref = _PrefixPreference([2, 3, 5, 7])
    scores = Scores()
    assert pref([9], scores) == ((0, 2), 1.)
    assert pref([9, 2], scores) == ((0, 3), 1.)
    assert pref([9, 2, 8], scores) == ((0, 5), 0.)
    assert pref([9, 2, 8, 5], scores) == ((0, 7), 0.)
    assert pref([9, 2, 8, 5, 7], scores) is scores


def show(s, t, zh='', gen=1):
    if zh:
        s.feed('pzh', 1, gen, zh)
    s.advance(now=t, movie=True)
    return s.lines()['cz']


def start():
    s = DisplaySlots()
    s.feed('pen', 1, SOURCE, 1)
    assert show(s, 1, ZH) == ZH
    s.feed('pen', 1, SOURCE + ' together', 1)
    return s


def test_one_hop_retraction_never_flashes_and_extension_is_immediate():
    s = start()
    assert show(s, 1.4, ZH[:-3]) == ZH
    assert show(s, 1.49, ZH + '并出发了') == ZH + '并出发了'


def test_repeated_retractions_cannot_restart_grace_period():
    s = start()
    assert show(s, 1.4, ZH[:-3]) == ZH
    assert show(s, 1.52, ZH[:-4]) == ZH
    assert show(s, 1.57) == ZH[:-4]


def test_new_generation_cannot_restore_held_chinese():
    s = start()
    assert show(s, 1.4, ZH[:-2]) == ZH
    s.feed('pen', 1, SOURCE, 2)
    assert show(s, 1.41, '予定', 2) == '予定'
    assert show(s, 2, ZH, 1) == '予定'


@pytest.mark.parametrize('text', ['没有路线', '共2条', '不去了'])
def test_retraction_grace_never_defers_corrected_number_or_negative(text):
    assert show(start(), 1.4, text) == text


def test_waiting_for_a_final_retains_the_most_recent_visible_extension():
    s = start()
    s.feed('fen', 1, SOURCE + ' together.')
    s.feed('pen', 2, 'Then', 2)
    s.feed('pzh', 2, 2, '然后')
    assert show(s, 1.5) == ZH
    extended = ZH + '然后一起出发'
    assert show(s, 1.98, extended) == extended
    assert show(s, 2.05, ZH[:2]) == extended
    assert show(s, 2.12) == '然后'
    assert s.lines()['pz'] == extended


def test_target_language_receives_its_own_reading_time():
    s = start()
    s.feed('pen', 1, SOURCE, 2)
    assert show(s, 3, '移動の計画を立てた', 2) == '移動の計画を立てた'
    s.feed('fen', 1, SOURCE)
    s.feed('fzh', 1, '', '移動の計画を立てた')
    s.feed('pen', 2, 'Then', 3)
    s.feed('pzh', 2, 3, 'その後')
    assert show(s, 3.5) == '移動の計画を立てた'
    assert show(s, 3.61) == 'その後'
