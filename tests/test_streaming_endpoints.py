"""Streaming endpoint regressions with a virtual clock and SentencePiece inputs.

A leading ▁ marks a word start. Each pass is 100 ms unless stated otherwise.
Short pauses exercise continuation and restarts, a long silence must drain
every word exactly once. This test never starts a model or an audio helper.
"""
import re

import pytest

from livesub.parakeet import StreamingText

PASS = .1          # one recognizer pass = one push


def pieces(text):
    """SentencePiece 风格切片：空白后 ▁ 开新词，'|' 之后是裸续片，标点各自成片。"""
    out = []
    for m in re.finditer(r"[A-Za-z0-9]+(?:\|[A-Za-z0-9]+)*|[.,?!;:'’$%\-]", text):
        tok = m.group()
        starts_word = m.start() == 0 or text[m.start() - 1].isspace()
        if tok[0].isalnum():
            parts = tok.split('|')
            out.append(('▁' if starts_word else '') + parts[0])
            out.extend(parts[1:])
        else:
            out.append(('▁' if starts_word and tok == '$' else '') + tok)   # '$3' 的 ▁ 在 $ 上
    return out


def word_pieces(text):
    """按词分组：一个词 = 到下一个 ▁ 片之前的所有片（含紧随的标点）。"""
    groups = []
    for piece in pieces(text):
        if piece.startswith('▁') or not groups:
            groups.append([piece])
        else:
            groups[-1].append(piece)
    return groups


class Rig:
    """虚拟时钟驱动 StreamingText。记录每次提交与每个非空预览（及其所属句）。"""

    def __init__(self):
        self.stream = StreamingText()
        self.now = 0.
        self.done = []          # 全部提交句，按顺序
        self.previews = []      # (所属句在 done 里的下标, 文本)

    def push(self, tokens=(), *, dt=PASS, silence=0.):
        self.now += dt
        done, preview = self.stream.push(list(tokens), self.now, silence)
        self.done += done
        if preview:
            self.previews.append((len(self.done), preview))
        return done, preview

    def speak(self, text, *, dt=PASS):
        """一词一拍。"""
        return [self.push(word, dt=dt) for word in word_pieces(text)]

    def burst(self, text):
        """全部片塞进一拍（识别器重说前缀、或整句一口气解码出来）。"""
        return self.push(pieces(text))

    def piece_by_piece(self, text):
        """每片一拍、每片后一个空拍：句点单独成拍再空一拍也不许剁。"""
        for piece in pieces(text):
            self.push([piece])
            self.push(())

    def pause(self, seconds, *, step=PASS):
        """说话人停 `seconds`；silence 随时间线性增长。返回停顿期间提交的句子。"""
        before = len(self.done)
        for i in range(1, max(1, round(seconds / step)) + 1):
            self.push((), dt=step, silence=step * i)
        return self.done[before:]

    def settle(self, *, silence=3., passes=20):
        """本轮说完。返回收尾期间提交的句子；收尾后不得再有残余。"""
        before = len(self.done)
        for _ in range(passes):
            self.push((), dt=.2, silence=silence)
        assert not self.stream.text.strip(), f'残余未提交: {self.stream.text!r}'
        return self.done[before:]

    def transcript(self):
        return list(self.done)

    def preview_texts(self):
        return [text for _, text in self.previews]

    def orphaned_previews(self):
        """首现审计：每个预览都必须是"从所属句起的剩余转写"的开头——上屏过的字最终都按序提交，
        被抛弃的重启头、改写过的片段从未上屏。从句再切分（but 挪到下一行）不算抛弃。"""
        orphaned = []
        for i, text in self.previews:
            if i >= len(self.done):
                orphaned.append((i, text))
                continue
            rest = ' '.join(self.done[i:]).casefold()
            if not rest.startswith(text.casefold()):
                orphaned.append((i, text))
        return orphaned


def words_of(sentences):
    return [w.strip(',').casefold() for s in sentences for w in s.split()]


# 短暂停顿后的从句 / 未完成短语

UNFINISHED = [
    ('I think we should', 'leave before noon.'),
    ('We need', 'to go now.'),
    ('The plan was', 'to leave early.'),
    ('She said', 'she would call later.'),
    ('It’s going', 'to rain.'),
    ('We were', 'thinking about the plan.'),
]


@pytest.mark.parametrize('head,rest', UNFINISHED)
@pytest.mark.parametrize('pause', [.2, .4, .6])
def test_brief_pause_inside_unfinished_phrase_does_not_cut(head, rest, pause):
    """换气/思考停顿落在未完成短语后：什么都不提交，后续从句接回同一句。"""
    r = Rig()
    r.speak(head)
    assert r.pause(pause) == []
    r.speak(rest)
    r.settle()
    assert r.transcript() == [f'{head} {rest}']


def test_growing_silence_between_words_does_not_cut():
    """silence 读数随停顿累积到 .8（仍不到句末）也不许剁。"""
    r = Rig()
    silence = 0.
    for word in word_pieces('I did not go.'):
        r.push(word, silence=silence)
        silence += .1
        r.push((), silence=silence)
    r.settle()
    assert r.transcript() == ['I did not go.']


def test_spurious_silence_spike_right_after_a_word_does_not_cut():
    """silence 读数瞬间跳高（mic 伪读）但词刚说完不久，随后的 not 仍接回去。"""
    r = Rig()
    r.speak('I did')
    r.push((), silence=.9)
    r.push((), silence=.2)
    r.speak('not go.')
    r.settle()
    assert r.transcript() == ['I did not go.']


def test_incomplete_subword_across_one_empty_pass_stays_out_of_preview():
    r = Rig()
    r.push(pieces('We were thi'))
    assert r.pause(PASS) == []
    assert set(r.preview_texts()) == {'We were'}    # 续片拍与空拍都只给到 'We were'，thi 不上屏
    r.push(['nking', '▁about', '▁the', '▁plan', '.'])
    r.settle()
    assert r.transcript() == ['We were thinking about the plan.']


def test_empty_pass_between_every_piece_does_not_cut():
    r = Rig()
    for piece in pieces('I think we should leave before noon.'):
        r.push([piece])
        r.push(())
    r.settle()
    assert r.transcript() == ['I think we should leave before noon.']


@pytest.mark.parametrize('pause_after', ['January', 'weekend', None])
def test_long_sentence_pauses_do_not_add_cuts(pause_after):
    """长句只在 because 前按从句规则切一次；停顿落在哪都不多切、不少词。"""
    left = 'We started the project in January and the team worked every weekend'
    right = 'because the deadline was Friday.'
    r = Rig()
    if pause_after == 'January':
        r.speak('We started the project in January')
        r.pause(.3)
        r.speak('and the team worked every weekend')
    else:
        r.speak(left)
    if pause_after == 'weekend':
        r.pause(.3)
    r.speak(right)
    r.settle()
    assert r.transcript() == [left, 'Because the deadline was Friday.']
    assert words_of(r.transcript()) == words_of([left + ' ' + right])


def test_comma_clause_cut_keeps_every_word_exactly_once():
    line = 'We may start out a little slowly, but we expect to work harder later on.'
    r = Rig()
    r.speak(line)
    r.settle()
    assert r.transcript() == ['We may start out a little slowly,', 'But we expect to work harder later on.']
    assert words_of(r.transcript()) == words_of([line])
    assert not r.orphaned_previews()


@pytest.mark.parametrize('condition', ['if', 'unless'])
def test_condition_stays_with_its_instruction_across_brief_pause(condition):
    r = Rig()
    r.speak(f'Please keep the door of the meeting room closed {condition}')
    assert r.pause(.4) == []
    r.speak('you need to go outside.')
    r.settle()
    assert r.transcript() == [f'Please keep the door of the meeting room closed {condition} you need to go outside.']


# 否定

@pytest.mark.parametrize('head', ['I did', 'I can', 'I was', 'We will', 'You should'])
def test_negation_after_brief_pause_stays_attached(head):
    r = Rig()
    r.speak(head)
    assert r.pause(.6) == []
    r.speak('not go.')
    r.settle()
    assert r.transcript() == [f'{head} not go.']


def test_negation_split_into_subwords_is_never_shown_half():
    """'cannot' 被拆成 ▁can + not：'I can' 不得作为预览/提交出现。"""
    r = Rig()
    for piece in pieces('I can|not go.'):
        r.push([piece])
    r.settle()
    assert r.transcript() == ['I cannot go.']
    assert 'I can' not in r.preview_texts()


def test_negation_starting_a_new_sentence_stays_separate():
    r = Rig()
    r.speak('I did.')
    r.speak('Not really.')
    r.settle()
    assert r.transcript() == ['I did.', 'Not really.']


@pytest.mark.parametrize('head,rest', [
    ('I did.', 'I did not.'), ('We can.', 'We can never do that.'), ('I did.', 'I did but I failed.'),
])
def test_restart_with_explicit_reversal_keeps_both_sides(head, rest):
    """明示的反转（not / never / but）不许被当成重启吞掉前半句。"""
    r = Rig()
    r.burst(head)
    r.burst(rest)
    r.settle()
    assert r.transcript() == [head, rest]


@pytest.mark.parametrize('rest', ['I did nothing wrong.', 'I did before noon.', 'I did notice that.'])
def test_restart_whose_extension_only_starts_like_a_negation_merges(rest):
    """第二份以 n-/b- 开头但不是 not/never/but：仍是重启，旧头丢弃。"""
    r = Rig()
    r.burst('I did.')
    r.burst(rest)
    r.settle()
    assert r.transcript() == [rest]


def test_partial_negation_subword_holds_head_until_resolved():
    r = Rig()
    r.burst('I did.')
    assert r.push(['▁I', '▁did', '▁n']) == ([], '')
    assert r.push(['ot', '.']) == (['I did.'], '')
    assert r.settle() == ['I did not.']


# 数字 / 单位 / 小数

@pytest.mark.parametrize('head,rest', [
    ('It weighs 5', 'kilograms.'), ('The room is 12', 'feet wide.'),
    ('We were doing 60', 'miles per hour.'), ('That is 25', 'percent more.'),
    ('I will be there in 5', 'minutes.'), ('They paid 2.5', 'million dollars.'),
])
def test_number_keeps_its_unit_across_brief_pause(head, rest):
    r = Rig()
    r.speak(head)
    assert r.pause(.4) == []
    r.speak(rest)
    r.settle()
    assert r.transcript() == [f'{head} {rest}']


DECIMALS = ['It costs 3.14 dollars.', 'Pi is about 3.14 roughly.', 'Version 1.2.3 is out.',
            'It costs $3.50 or so.', 'Pi is 3.14.', 'It costs $3.50.']


@pytest.mark.parametrize('text', DECIMALS)
def test_decimal_point_in_own_pass_with_pauses_never_cuts(text):
    """小数点单独一拍、前后各一次短停顿：数字不许被剁开。"""
    r = Rig()
    seq = pieces(text)
    for piece, nxt in zip(seq, seq[1:] + [None]):
        r.push([piece])
        if piece == '.' and nxt and nxt[:1].isalnum():
            r.pause(.2)
    r.settle()
    assert r.transcript() == [text]


def test_trailing_digit_period_waits_for_a_real_pause():
    """'3.' 可能是小数开头：短停顿不提交，真停顿照常提交。"""
    r = Rig()
    r.speak('The answer is 3.')
    assert r.pause(.3) == []
    assert r.settle() == ['The answer is 3.']


@pytest.mark.parametrize('text,expected', [
    ('The answer is 3. People left.', ['The answer is 3.', 'People left.']),
    ('Count to 3. 4 people left.', ['Count to 3.', '4 people left.']),
])
def test_number_then_new_sentence_still_splits(text, expected):
    r = Rig()
    r.speak(text)
    r.settle()
    assert r.transcript() == expected


@pytest.mark.parametrize('text', ['Meet at 9 a.m.', 'It is 12:30 p.m. Eastern time.', 'The company cut 10,000 jobs.',
                                  'Up 12 percent.', 'Pi is about 3.14 roughly.'])
def test_numbers_with_time_percent_thousands_stay_whole(text):
    r = Rig()
    r.speak(text)
    r.pause(.3)
    r.settle()
    assert r.transcript() == [text]


# 缩写

ABBREVIATIONS = [
    'Dr. Bell arrived.', 'Mr. Chen or Mrs. Lee tomorrow.', 'Ms. Wang met Prof. Lee.',
    'St. Louis is hot, Mt. Fuji is tall.', 'Apple vs. Google in court.', 'It is approx. 5 minutes away.',
    'The U.S. Army arrived.', 'A U.N. Security Council report.', 'I work for the U.S. Department of Energy.',
    'Meet at 9 a.m. Eastern time.', 'It is 9 A.M. today.', 'She has a Ph.D. in physics.',
    'Try it, e.g. with salt.', 'Apple Inc. announced record profits.',
]


@pytest.mark.parametrize('text', ABBREVIATIONS)
def test_abbreviation_period_is_not_a_sentence_end(text):
    r = Rig()
    r.piece_by_piece(text)
    r.settle()
    assert r.transcript() == [text]


@pytest.mark.parametrize('text,expected', [
    ('We live in the U.S. Next year we move.', ['We live in the U.S.', 'Next year we move.']),
    ('He works at Apple Inc. The pay is good.', ['He works at Apple Inc.', 'The pay is good.']),
    ('It is 9 a.m. We left.', ['It is 9 a.m.', 'We left.']),
    ('Bring food, etc. We left early.', ['Bring food, etc.', 'We left early.']),
])
def test_abbreviation_before_real_new_sentence_still_splits(text, expected):
    r = Rig()
    r.speak(text)
    r.settle()
    assert r.transcript() == expected


@pytest.mark.parametrize('text', ['We live in the U.S.', 'It is 9 a.m.', 'Meet Dr.', 'She has a Ph.D.', 'Bring food, etc.'])
def test_trailing_abbreviation_commits_after_a_real_pause(text):
    """话说完停在缩写上：不许永久卡住，长停顿后整句提交且不添不减。"""
    r = Rig()
    r.speak(text)
    r.pause(.3)
    r.settle()
    assert r.transcript() == [text]


# 人名

NAMES = ['John F. Kennedy spoke.', 'Mary J. Blige sang.', 'Robert f. Smith testified.', 'Dr. Bell paid 3.14.',
         'Ms. Wang met Prof. Lee.', 'O’Brien arrived late.', 'Jean-Luc Picard arrived.']


@pytest.mark.parametrize('text', NAMES)
def test_name_with_initial_title_or_apostrophe_is_not_cut(text):
    r = Rig()
    r.piece_by_piece(text)
    r.settle()
    assert r.transcript() == [text]


def test_name_arriving_in_subwords_across_one_empty_pass():
    r = Rig()
    r.push(pieces('John F.'))
    r.push(['▁Ke'])
    assert r.pause(PASS) == []
    assert all(p.startswith('John F.') and not p.endswith('Ke') for p in r.preview_texts())
    r.push(['nnedy', '▁spoke', '.'])
    r.settle()
    assert r.transcript() == ['John F. Kennedy spoke.']


def test_answer_letter_then_new_sentence_still_splits():
    r = Rig()
    r.speak('I got a B. Next time study.')
    r.settle()
    assert r.transcript() == ['I got a B.', 'Next time study.']


# 重启

@pytest.mark.parametrize('head,rest', [
    ('I left.', 'I left my phone in the kitchen.'), ('She said.', 'She said she would call later.'),
    ('We need.', 'We need to go now.'), ('I think we.', 'I think we should leave before noon.'),
    ('It’s going.', 'It’s going to rain.'),
])
def test_restart_in_the_next_pass_merges_and_drops_abandoned_head(head, rest):
    r = Rig()
    r.burst(head)
    r.burst(rest)
    r.settle()
    assert r.transcript() == [rest]
    assert not r.orphaned_previews()


@pytest.mark.parametrize('line,expected', [
    ('We went. We stayed.', ['We went.', 'We stayed.']), ('We went. We went.', ['We went.', 'We went.']),
    ('Go! Go! Go!', ['Go!', 'Go!', 'Go!']), ('We win. We winter here.', ['We win.', 'We winter here.']),
    ('Go. Go faster.', ['Go.', 'Go faster.']), ('Did we? Did we lose?', ['Did we?', 'Did we lose?']),
    ('No. No way.', ['No.', 'No way.']), ('Yes. Yes. Next topic.', ['Yes.', 'Yes.', 'Next topic.']),
    ('I left. I left.', ['I left.', 'I left.']),
])
def test_real_repeats_and_similar_words_are_not_merged(line, expected):
    for feed in ('burst', 'speak'):
        r = Rig()
        getattr(r, feed)(line)
        r.settle()
        assert r.transcript() == expected, feed


def test_restart_head_with_subwords_merges():
    r = Rig()
    r.burst('I le|ft.')
    r.push(())
    r.burst('I le|ft my pho|ne.')
    r.settle()
    assert r.transcript() == ['I left my phone.']


def test_endpoint_after_head_makes_it_a_real_sentence():
    """显式声学端点强于预测句号：头保留为真句。"""
    r = Rig()
    r.burst('I left.')
    r.push([None])
    r.burst('I left my phone in the kitchen.')
    r.settle()
    assert r.transcript() == ['I left.', 'I left my phone in the kitchen.']


# 标点晚到

def test_period_arriving_after_pause_commit_does_not_reopen():
    r = Rig()
    r.speak('Ready now')
    assert r.pause(1.) == ['Ready now']
    r.push(['.', '▁Next', '▁topic', '.'])
    r.settle()
    assert r.transcript() == ['Ready now', 'Next topic.']


def test_stray_punctuation_after_commit_is_dropped():
    r = Rig()
    r.speak('I left my phone in the kitchen')
    assert r.pause(1.2) == ['I left my phone in the kitchen']
    assert r.push(['.', ','])[0] == []
    r.speak('It was on the table.')
    r.settle()
    assert r.transcript() == ['I left my phone in the kitchen', 'It was on the table.']


@pytest.mark.parametrize('head,mark,rest', [
    ('We were there', ',', 'and we saw everything.'), ('Are you coming', '?', ''),
    ('Hello world', '.', ''), ('She asked if we were coming', '.', ''),
])
def test_punctuation_arriving_after_brief_pause_closes_the_same_sentence(head, mark, rest):
    r = Rig()
    r.speak(head)
    assert r.pause(.3) == []
    r.push([mark])
    r.speak(rest)
    r.settle()
    assert r.transcript() == [f'{head}{mark} {rest}'.strip()]


def test_ellipsis_arriving_dot_by_dot_is_one_boundary():
    r = Rig()
    r.speak('Wait')
    for _ in range(3):
        r.push(['.'])
        r.push(())
    r.speak('I am not sure.')
    r.settle()
    assert r.transcript() == ['Wait...', 'I am not sure.']


@pytest.mark.parametrize('pause', [.05, .1])
def test_late_period_then_restart_in_next_pass_merges(pause):
    """句点晚到一拍（词后先空一拍才给 '.'），重说紧随其后：仍按重启合并。
    （句点前后各空一拍共 .5s 已超出重启窗——那是防卡死设计，不在本测范围。）"""
    r = Rig()
    r.burst('I left')
    r.push((), dt=pause)
    r.push(['.'])
    r.burst('I left my phone.')
    r.settle()
    assert r.transcript() == ['I left my phone.']


def test_period_after_long_pause_commit_cannot_start_a_sentence_from_nothing():
    r = Rig()
    r.speak('Good night')
    assert r.pause(1.2) == ['Good night']
    assert r.push(['.'])[0] == []
    r.speak('See you tomorrow.')
    r.settle()
    assert r.transcript() == ['Good night', 'See you tomorrow.']


# 长停顿后应正常提交

@pytest.mark.parametrize('text', [
    'I left my phone in the kitchen', 'I think we should', 'We were thi', 'i left', 'Hello world.',
    'It costs 3.14.', 'We live in the U.S.', 'It is 9 a.m.', 'Meet at 9 a.m. Eastern time.',
])
def test_long_pause_commits_whatever_was_said(text):
    r = Rig()
    r.speak(text)
    assert r.pause(1.2) == [text[:1].upper() + text[1:]]
    assert r.settle() == []


def test_function_word_tail_waits_longer_but_not_forever():
    """'to' 结尾：1s 停顿继续等后文，再停 1s 到 2s 才认输提交。"""
    r = Rig()
    r.speak('I want to')
    assert r.pause(1.) == []
    assert r.pause(1.) == ['I want to']


def test_endpoint_commits_but_holds_function_word_tail():
    r = Rig()
    r.speak('Hello')
    assert r.push([None])[0] == ['Hello']
    r = Rig()
    r.speak('I want to')
    assert r.push([None])[0] == []
    r.speak('not go.')
    r.settle()
    assert r.transcript() == ['I want to not go.']


def test_opening_phrase_waits_for_main_clause_then_gives_up():
    r = Rig()
    r.speak('In March')
    assert r.pause(1.2) == []
    r.speak('we move.')
    r.settle()
    assert r.transcript() == ['In March we move.']
    r = Rig()
    r.speak('In March.')                      # 带句号的短语不等
    assert r.pause(.3) == ['In March.']
    r = Rig()
    r.speak('In March')
    assert r.settle() == ['In March']         # 真的只有这个短语：超时兜底


def test_silence_meter_stuck_at_zero_still_commits_by_age():
    """配乐把 silence 读数压成 0（实测见 9f1710f）：靠 age 兜底，不许永久挂住。"""
    r = Rig()
    r.speak('Hello world')
    for _ in range(30):
        r.push((), silence=0.)
    assert r.transcript() == ['Hello world']


def test_long_pause_with_pending_restart_head_commits_the_head():
    r = Rig()
    r.burst('I left.')
    assert r.pause(1.2) == ['I left.']
    assert r.settle() == []


# 首现保护

def test_abandoned_restart_head_never_reaches_preview():
    r = Rig()
    r.burst('I left.')
    r.speak('I left my phone in the kitchen.')
    r.settle()
    assert r.transcript() == ['I left my phone in the kitchen.']
    first = r.preview_texts()[0]
    assert first.startswith('I left ') and len(first.split()) >= 3     # 首现 = 旧头 + 至少一个新词
    assert not r.orphaned_previews()


def test_incomplete_subword_never_appears_at_normal_cadence():
    r = Rig()
    for piece in pieces('We were thi|nking about the plan.'):
        r.push([piece])
        r.push(())
    r.settle()
    assert r.transcript() == ['We were thinking about the plan.']
    assert r.preview_texts()[0] == 'We were'
    assert not any(p.endswith('thi') for p in r.preview_texts())


def test_single_word_is_not_flashed():
    r = Rig()
    r.push(['▁Hello'])
    for _ in range(2):
        r.push(())
    assert r.preview_texts() == []
    for _ in range(4):
        r.push(())
    assert r.preview_texts()[-1] == 'Hello'


def test_short_pronoun_burst_with_period_is_withheld_until_settled():
    """2–3 词代词短句 + 句号可能是重启的头：窗口内不送译，settle 后整句提交。"""
    r = Rig()
    assert r.burst('We went home.') == ([], '')
    assert r.pause(PASS) == []
    assert r.settle() == ['We went home.']


@pytest.mark.parametrize('script', [
    ['I left.', 'I left my phone in the kitchen.'],
    ['I think we should', 'leave before noon.'],
    ['It costs 3', '.14 dollars.'],
    ['Dr.', 'Bell arrived.'],
    ['I did.', 'I did not.'],
    ['We may start out a little slowly,', 'but we expect to work harder later on.'],
])
def test_every_preview_is_the_start_of_its_committed_sentence(script):
    """首现不变量：任何时刻上屏的预览都是所属提交句的开头——被抛弃/被改写的片段从未上屏。"""
    r = Rig()
    for part in script:
        r.burst(part)
        r.pause(.3)
    r.settle()
    assert not r.orphaned_previews()
    assert r.transcript()


# 断句回归

@pytest.mark.parametrize('head,how', [('I did', 'pause'), ('I can', 'pause'), ('I was', 'pause'), ('I can', 'endpoint')])
def test_negation_after_auxiliary_stays_attached(head, how):
    r = Rig()
    r.speak(head)
    if how == 'pause':
        r.pause(.9)
    else:
        r.push([None])
    r.speak('not go.')
    r.settle()
    assert r.transcript() == [f'{head} not go.']


@pytest.mark.parametrize('head,rest', [
    ('I think that we.', 'I think that we should leave before noon.'),
    ('I think it’s fine.', 'I think it’s fine, really.'),
])
def test_restart_after_four_word_head(head, rest):
    r = Rig()
    r.burst(head)
    r.burst(rest)
    r.settle()
    assert r.transcript() == [rest]


@pytest.mark.parametrize('where', ['before', 'inside'])
def test_breath_during_restart_preserves_only_the_extension(where):
    r = Rig()
    r.burst('I left.')
    if where == 'before':
        r.pause(.3)
        r.burst('I left my phone in the kitchen.')
    else:
        r.burst('I')
        r.pause(.3)
        r.burst('left my phone in the kitchen.')
    r.settle()
    assert r.transcript() == ['I left my phone in the kitchen.']


@pytest.mark.parametrize('text', [
    'Martin Luther King Jr. spoke at the rally.', 'Meet on Jan. 5 at noon.', 'Flight No. 5 is boarding.',
])
def test_no_split_at_name_date_or_number(text):
    r = Rig()
    r.speak(text)
    r.settle()
    assert r.transcript() == [text]


@pytest.mark.parametrize('text', ['The U.S. Government responded.', 'The U.K. Prime Minister spoke.'])
def test_government_names_after_initialism(text):
    r = Rig()
    r.speak(text)
    r.settle()
    assert r.transcript() == [text]


@pytest.mark.parametrize('text', ['J.K. Rowling wrote it.', 'John F. K. Smith spoke.'])
def test_multiple_initials_before_surname(text):
    r = Rig()
    r.speak(text)
    r.settle()
    assert r.transcript() == [text]
