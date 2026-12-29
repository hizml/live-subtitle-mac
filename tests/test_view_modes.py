"""显示模式、旧版设置迁移与长句排版均可在无图形界面下验证。"""
import pytest

from livesub.marquee import movie_page
from livesub.overlay import display_lines, view_preference
from livesub.slots import DisplaySlots


@pytest.mark.parametrize(('config', 'expected'), [
    ({}, 'movie'),
    ({'translation_only': False}, 'study'),
    ({'translation_only': True}, 'translation'),
    ({'view_mode': 'movie', 'translation_only': True}, 'movie'),
    ({'view_mode': 'study'}, 'study'),
    ({'view_mode': 'translation'}, 'translation'),
    ({'view_mode': ['bad'], 'translation_only': 'false'}, 'movie'),
])
def test_settings(config, expected):
    assert view_preference(config) == expected


def test_movie_holds_last_translation_until_current_translation_arrives():
    slots = DisplaySlots()
    slots.feed('pen', 1, 'Hi', 0)
    assert display_lines(slots.lines(), 'movie') == dict(
        pe='', pz='', ce='正在翻译…', cz='')
    slots.feed('fen', 1, 'Hi.')
    slots.feed('fzh', 1, '', '你好。')
    slots.feed('pen', 2, 'Next', 1)
    slots.advance()
    assert slots.disp == 2
    assert display_lines(slots.lines(), 'movie') == dict(
        pe='', pz='', ce='', cz='你好。')
    slots.feed('pzh', 2, 1, '下一步')
    assert display_lines(slots.lines(), 'movie') == dict(
        pe='', pz='', ce='', cz='下一步')
    assert display_lines(slots.lines(), 'study') == dict(
        pe='Hi.', pz='你好。', ce='Next …', cz='下一步')
    assert display_lines(slots.lines(), 'translation') == dict(
        pe='', pz='你好。', ce='', cz='下一步')
    slots.state_reset()
    assert display_lines(slots.lines(), 'movie') == dict(pe='', pz='', ce='', cz='')


def test_fallback_visible_and_identical_source_not_duplicated():
    lines = dict(pe='Hello.', pz='', ce='你好。 …', cz='你好。')
    assert display_lines(lines, 'study')['ce'] == ''
    assert display_lines(lines, 'translation')['pe'] == 'Hello.'
    assert display_lines(lines, 'movie')['cz'] == '你好。'
    assert display_lines(dict(lines, cz='⚠ No translation.'), 'movie')['cz'] == '⚠ No translation.'
    assert lines['ce'] == '你好。 …'


@pytest.mark.parametrize(('text', 'avail', 'expected'), [
    ('', 10, ''),
    ('你好。', 3, '你好。'),
    ('一二三四，五', 4, '一二三\n四，五'),
    ('一二三四五六七八九', 4, '五六七八\n九'),
    ('one two three', 7, 'one two\nthree'),
    ('one\ntwo   three', 7, 'one two\nthree'),
    ('longword', 3, 'gwo\nrd'),
    ('中文', 0, '中\n文'),
])
def test_movie_two_lines_keep_latest_words(text, avail, expected):
    assert movie_page(text, avail, len) == expected


def test_movie_uses_measured_width():
    width = lambda part: sum(2 if not c.isascii() else 1 for c in part)
    assert movie_page('新闻 news', 5, width) == '新闻\nnews'


def test_movie_burst_gives_every_translation_a_turn():
    s = DisplaySlots()
    for seq in range(1, 4):
        s.feed('fen', seq, f'Sentence {seq}')
        s.feed('fzh', seq, '', f'第{seq}句')
    for t, expected in [(10, 1), (10.59, 1), (10.61, 2), (11.19, 2), (11.22, 3)]:
        s.advance(now=t, movie=True)
        assert display_lines(s.lines(), 'movie')['cz'] == f'第{expected}句'


def test_movie_waits_briefly_for_late_first_translation_then_times_from_display():
    s = DisplaySlots()
    s.feed('fen', 1, 'First.')
    s.feed('pen', 2, 'Second', 1)
    s.feed('pzh', 2, 1, '第二句')
    s.advance(now=10, movie=True)
    assert s.disp == 1
    s.feed('fzh', 1, '', '第一句')
    s.advance(now=10.5, movie=True)
    s.advance(now=11.0, movie=True)
    assert s.lines()['cz'] == '第一句'
    s.advance(now=11.11, movie=True)
    assert s.lines()['cz'] == '第二句'


def test_movie_wait_for_missing_translation_is_bounded():
    s = DisplaySlots()
    s.feed('fen', 1, 'First.')
    s.feed('pen', 2, 'Second', 2)
    s.feed('pzh', 2, 2, '第二句')
    s.advance(now=10, movie=True)
    s.advance(now=10.61, movie=True)
    assert s.disp == 2
    s.feed('fzh', 1, '', '第一句')
    s.advance(now=11, movie=True)
    assert display_lines(s.lines(), 'movie')['cz'] == '第二句'


def test_movie_changed_final_gets_a_turn_without_extending_unchanged_partial():
    for final, expected in [('第一', 2), ('第一句', 1)]:
        s = DisplaySlots()
        s.feed('pen', 1, 'First', 1)
        s.feed('pzh', 1, 1, '第一')
        s.advance(now=10, movie=True)
        s.feed('fen', 1, 'First.')
        s.feed('fzh', 1, '', final)
        s.feed('fen', 2, 'Second.')
        s.feed('fzh', 2, '', '第二句')
        s.advance(now=11, movie=True)
        assert s.disp == expected
        s.advance(now=11.61, movie=True)
        assert s.disp == 2


def test_bilingual_still_rolls_immediately_to_show_both():
    s = DisplaySlots()
    s.feed('fen', 1, 'First.')
    s.feed('pen', 2, 'Second', 1)
    s.feed('pzh', 2, 1, '第二句')
    s.advance(now=10)
    s.feed('fzh', 1, '', '第一句')
    assert s.lines()['pz'] == '第一句' and s.lines()['cz'] == '第二句'
