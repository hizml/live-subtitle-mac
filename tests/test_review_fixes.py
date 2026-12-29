"""Agent审查修复的回归测试"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from livesub.sentence import SentenceMachine
import time
from livesub.slots import DisplaySlots


class TestPunctRuns:
    def test_ellipsis_one_cut(self):
        # 连续句点不产生 '.' '.' 垃圾碎片；各带标点的部分各自成句
        m = SentenceMachine()
        m.feed('Wait... really?')
        out, _, _ = m.feed('Wait... really?')
        assert out == ['Wait...', 'really?']

    def test_cjk_double_punct(self):
        m = SentenceMachine()
        m.feed('真的吗？！还在说')
        out, live, _ = m.feed('真的吗？！还在说')
        assert out == ['真的吗？！']
        assert live == '还在说'


class TestCJKAgreement:
    def test_char_level_agree(self):
        m = SentenceMachine()
        m.feed('今天天气很好我们出去玩')
        out, live, ok = m.feed('今天天气很好我们出去玩吧')
        # 单字粒度：公共前缀"今天天气很好我们出去玩"落定（词级会整串弃）
        assert ok == '今天天气很好我们出去玩'


class TestStateSoftNoReset:
    def test_lang_switch_keeps_chain(self):
        """P0 回归：语言切换(state_soft)不得清槽——清了 disp=1 而 seq=43 链不过去"""
        s = DisplaySlots()
        t = 100.0
        for i in range(1, 5):
            s.feed('fen', i, o=f's{i}')
            s.feed('fzh', i, t=f'中{i}')
            s.feed('pen', i + 1, o=f'p{i+1}')
            s.advance(now=t)
            t += 2.0
        assert s.disp == 5
        # state_soft 模拟：不清槽（overlay 层保证），槽位继续推进不受影响
        s.feed('fen', 5, o='s5')
        s.feed('fzh', 5, t='中5')
        s.feed('pen', 6, o='p6')
        s.last_roll = 0
        s.advance(now=time.time())
        assert s.disp == 6


class TestSessionReset:
    def test_full_reset_restores_chain(self):
        """会话复位(state)：槽清零 + disp=1，之后 seq 从 1 重新开始能对上"""
        s = DisplaySlots()
        s.feed('fen', 43, o='old')
        s.state_reset()
        s.feed('pen', 1, o='new sentence')
        s.advance()
        assert s.lines()['ce'] == 'new sentence …'
