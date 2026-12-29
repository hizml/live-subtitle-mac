"""流式行尾随窗口（纯逻辑）"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from livesub.marquee import tail_page


def width(s):                      # 等宽：一个字符一个单位
    return len(s)


def test_fits_whole_text():
    assert tail_page('abc def', 100, width) == 0


def test_window_is_longest_suffix_that_fits_on_word_boundary():
    text = ' '.join(f'w{i}' for i in range(20))       # w0 w1 … w19，每词占 3 字符
    start = tail_page(text, 10, width)
    assert text[start:] == 'w18 w19'                  # 最新两词放得下，再多一个词放不下
    assert start == text.index('w18 w19')


def test_growing_text_advances_page_without_recomputing_from_start():
    text = ' '.join(f'w{i}' for i in range(20))
    start = tail_page(text, 10, width)
    grown = ' '.join(f'w{i}' for i in range(25))
    expect = grown.index('w23 w24')
    assert tail_page(grown, 10, width, start) == tail_page(grown, 10, width) == expect
    assert grown[expect:] == 'w23 w24'                # 最新文字始终在窗口里


def test_newest_word_never_falls_outside_window():
    """固定 6.7 字/秒的慢滚追不上 240wpm（≈24 字符/秒）：尾随窗口必须永远含末尾"""
    text = ' '.join(f'word{i}' for i in range(60))
    start = 0
    for n in range(5, len(text) + 1, 7):              # 文本生长
        start = tail_page(text[:n], 30, width, start)
        assert text[:n][start:]                       # 窗口非空
    assert text[start:].endswith('word59')


def test_cjk_steps_by_character():
    text = '今天天气很好我们出去玩吧'
    start = tail_page(text, 5, width)
    assert text[start:] == '们出去玩吧'


def test_mixed_width_uses_real_widths():
    w = lambda s: sum(2 if ord(ch) > 127 else 1 for ch in s)
    text = 'a中b中c'                             # 宽度 1+2+1+2+1
    start = tail_page(text, 3, w)
    assert text[start:] == '中c'                  # 按真实宽度算：'b中c' 是 4，放不下


def test_single_word_wider_than_window_shows_its_tail():
    assert tail_page('abcdefghij', 3, width) == 7
    assert tail_page('abcdefghij', 3, width) == len('abcdefghij') - 3


def test_invalid_start_is_clamped():
    assert tail_page('abc', 10, width, 99) == 0
    assert tail_page('abc', 10, width, -5) == 0
