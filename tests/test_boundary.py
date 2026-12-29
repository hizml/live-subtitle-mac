from livesub.sentence import SentenceMachine
from livesub.boundary import is_internal_period


def at(text, word):
    """text 里第一个 word 词元之后那个位置的 is_internal_period 结果"""
    v = SentenceMachine._view_of(text)
    hits = [i for i, t in enumerate(v['tokens']) if t == word]
    return is_internal_period(v, hits[0] + 1)


# ── 应保护：句内点 → True（阻止断句） ──
def test_titles():
    assert at('Dr. Smith arrived.', 'Dr')
    assert at('Ask Mr. Chen or Mrs. Lee tomorrow.', 'Mr')
    assert at('Ms. Wang met Prof. Lee.', 'Ms')
    assert at('Ms. Wang met Prof. Lee.', 'Prof')
    assert at('St. Louis is hot, Mt. Fuji is tall.', 'St')
    assert at('Apple vs. Google in court.', 'vs')


DOTTED = [('The U.S. economy is strong.', 'U'), ('The U.S. economy is strong.', 'S'),
          ('Meet at 9 a.m. today.', 'a'), ('Meet at 9 a.m. today.', 'm'),
          ('It is 9 A.M. today.', 'A'), ('It is 9 A.M. today.', 'M'),
          ('e.g. i.e. etc. are Latin.', 'e'), ('e.g. i.e. etc. are Latin.', 'g'),
          ('The U.S.S.R. collapsed.', 'U'), ('The U.S.S.R. collapsed.', 'R'),
          ('She has a Ph.D. in physics.', 'Ph'), ('She has a Ph.D. in physics.', 'D'),
          ('John F. Kennedy spoke.', 'F'),                   # 中间名缩写
          ('Robert f. Smith testified.', 'f')]               # ASR 大小写翻转也要保护


def test_dotted_abbreviations():
    for text, word in DOTTED:
        assert at(text, word), (text, word)


def test_numbers():
    assert at('Pi is 3.14 roughly.', '3')
    assert at('Version v1.2 shipped.', 'v1')
    assert at('It costs $3.50 or so.', '3')
    assert at('Version 1.2.3 is out.', '1')
    assert at('Version 1.2.3 is out.', '2')
    assert at('第3.14条', '3')                    # CJK 混排里的小数照样保护


def test_domains():
    assert at('Visit example.com today.', 'example')
    assert at('See www.example.org for details.', 'www')
    assert at('See www.example.org for details.', 'example')
    assert at('Go to http://example.com now.', 'example')   # :// 不含句点，只看 .com
    assert at('Download Node.JS first.', 'Node')


def test_incomplete_abbreviation_waits():
    """流式未完成：单字母/称谓+句点在假设末尾，等下一拍再判，不许剁出 "The U." """
    assert at('The U.', 'U')
    assert at('The U.S', 'U')                    # 链内，末尾还没有句点
    assert at('Meet at 9 a.', 'a')
    assert at('Dr.', 'Dr')                       # 称谓后面名字还没来


# ── 不保护：真句末 / 非句点 → False（正常断句） ──
ENDS = [('Hello world. Next sentence.', 'world'),          # 正常句末
        ('We live in the U.S. Next year we move.', 'S'),   # 真正句末 U.S. Next
        ('It is 9 a.m. We left.', 'm'),
        ('The answer is B. Next question.', 'B'),
        ('He works at Apple Inc. The pay is good.', 'Inc'),
        ('Wait... I am not sure.', 'Wait'),                # 省略号
        ('So... we went home.', 'So'),
        ('He paused... then continued.', 'paused'),
        ('Hello world...', 'world'),
        ('Really? Yes.', 'Really'),                        # 问号叹号不是句点
        ('Wow! Next.', 'Wow'),
        ('Are you in the U.S.? Yes.', 'S'),                # 句点+问号 = 句末
        ('At 9 a.m.! Great.', 'm'),
        ('At 9 a.m.; we left.', 'm'),
        ('The count is 3.', '3'),                          # 数字真句末
        ('Visit example.com.', 'com'),                     # 域名真句末
        ('He said "U.S." Then left.', 'S')]


def test_sentence_ends_not_protected():
    for text, word in ENDS:
        assert not at(text, word), (text, word)


def test_cjk():
    assert not at('中文。English', '文')           # 句号不是 '.'
    assert not at('中文. English', '文')           # CJK 后的 ASCII 句点 = 句末
    assert not at('日本語。次の文', '語')
    assert not at('한국어. Next', '어')
    assert not at('计划A. 进行中', 'A')            # 单字母后接 CJK：不算缩写链


def test_null_and_out_of_range():
    assert not is_internal_period(None, 1)
    assert not is_internal_period({}, 1)
    empty = SentenceMachine._view_of('')
    assert not is_internal_period(empty, 0) and not is_internal_period(empty, 1)
    dots = SentenceMachine._view_of('...')        # 只有标点，无词元
    assert not is_internal_period(dots, 0) and not is_internal_period(dots, 1)
    v = SentenceMachine._view_of('Dr. Smith')
    assert not is_internal_period(v, -1) and not is_internal_period(v, 0)
    assert not is_internal_period(v, 3)           # 越过 len(tokens)
    assert not is_internal_period(v, 2)           # p==len(tokens)：trailing 为空，无句点


def test_acronym_arrives_over_multiple_frames():
    m = SentenceMachine()
    final = 'The U.S. economy is strong. Next.'
    emitted = [s for hyp in ['The U.', 'The U.S.', final, final] for s in m.feed(hyp)[0]]
    assert emitted == ['The U.S. economy is strong.', 'Next.']


def test_lowercase_and_spaced_numbers_do_not_suppress_sentence_boundaries():
    assert not at('Done. next one.', 'Done')
    assert not at('Count to 3. 4 people left.', '3')
    assert not at('A. B', 'A')
