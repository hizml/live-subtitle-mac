"""断句器与句子机单测（纯逻辑：词元一致性 + 句界存活验证 + 活文本流式）"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from livesub.sentence import SentenceMachine, is_mostly_cjk


def feed2(m, hyp):
    """喂两拍相同假设，返回第二拍结果（模拟两拍一致落定）"""
    m.feed(hyp)
    return m.feed(hyp)


class TestEmission:
    def test_first_tick_no_agreement(self):
        # LocalAgreement：第一拍无前拍可比，不发射
        m = SentenceMachine()
        out, live, ok = m.feed('Hello world.')
        assert out == [] and ok == ''
        assert live == 'Hello world.'      # 活文本当拍上屏（跟手，不冻屏）

    def test_stable_sentence_emits(self):
        # 两拍一致 + 句号双拍存活 → 立即发射（不再持有等新文本）
        m = SentenceMachine()
        out, live, ok = feed2(m, 'Hello world.')
        assert out == ['Hello world.']
        assert live == '' and ok == ''

    def test_continuation_no_dup(self):
        m = SentenceMachine()
        feed2(m, 'One two.')
        out, live, ok = m.feed('One two. Three four')
        assert out == []                    # 新词未两拍一致，不发射
        assert live == 'Three four'         # 已发射部分从活文本切掉（不重复）
        m.feed('One two. Three four.')    # 句号刚出现（上一拍没有）→ 存活验证未过
        out, live, ok = m.feed('One two. Three four.')   # 双拍存活 → 发射续句
        assert out == ['Three four.']
        assert live == ''

    def test_multi_sentence_burst(self):
        m = SentenceMachine()
        out, _, _ = feed2(m, 'A one. B two. C three.')
        assert out == ['A one.', 'B two.', 'C three.']

    def test_decimal_not_split(self):
        m = SentenceMachine()
        out, _, _ = feed2(m, 'It costs 3.5 dollars.')
        assert out == ['It costs 3.5 dollars.']

    def test_version_number(self):
        m = SentenceMachine()
        out, _, _ = feed2(m, 'Version 2.11.3 is out.')
        assert out == ['Version 2.11.3 is out.']

    def test_ellipsis_one_cut(self):
        # 连续句点只切一次，各带自己的标点
        m = SentenceMachine()
        out, _, _ = feed2(m, 'Wait... really?')
        assert out == ['Wait...', 'really?']

    def test_cjk_double_punct(self):
        m = SentenceMachine()
        out, _, _ = feed2(m, '真的吗？！')
        assert out == ['真的吗？！']

    def test_cjk_emits(self):
        m = SentenceMachine()
        out, live, ok = feed2(m, '你好。还在说')
        assert out == ['你好。']
        assert live == '还在说' and ok == '还在说'


class TestBoundarySurvival:
    def test_transient_period_held(self):
        """单拍瞬态句号不许剁句（'This is a very.'→下一拍改写为长句）"""
        m = SentenceMachine()
        m.feed('This is a very.')
        out, live, ok = m.feed('This is a very long sentence')
        assert out == []
        assert live == 'This is a very long sentence'

    def test_period_flip_holds(self):
        """上一拍句号、当前拍改逗号（说话人未完）：不许按旧句号发射"""
        m = SentenceMachine()
        m.feed('quickly. while the speaker')
        out, live, ok = m.feed('quickly, while the speaker is')
        assert out == []
        assert 'while' in ok                 # 词元一致不受标点翻转影响

    def test_cjk_breath_period_held(self):
        """中文换气误句号（'拉不。'→'拉不上'）不许剁成断字残句"""
        m = SentenceMachine()
        m.feed('这个拉链都拉不。')
        out, live, ok = m.feed('这个拉链都拉不上，这是有拉链的吗')
        assert out == []
        assert ok == '这个拉链都拉不'       # 落定停在误句号前（'上'是新词未落定）
        assert '拉不上' in live             # 活文本完整跟上

    def test_persistent_period_emits(self):
        m = SentenceMachine()
        m.feed('Go away.')
        out, live, ok = m.feed('Go away.')
        assert out == ['Go away.']


class TestPunctInsensitiveAgreement:
    def test_cjk_punct_flip_no_collapse(self):
        """标点翻转（，↔、）不打塌一致前缀——12s长句冻屏根因"""
        m = SentenceMachine()
        m.feed('女士们，先生们。')
        m.feed('女士们、先生们，大家好')
        out, live, ok = m.feed('女士们、先生们，大家好这里是')
        assert ok.startswith('女士们')
        assert '大家好' in ok                  # 翻转点之后的文本照常落定

    def test_head_rewrite_holds_not_fossil(self):
        """ASR 改写（含重复词幻觉消失）：发射边界之后允许自我修正，不化石"""
        m = SentenceMachine()
        m.feed('continuous breath. Breath without any pause in th')
        out, live, ok = m.feed('continuous breath without any pause in the')
        assert out == []                      # 'breath.'句号未双拍存活→不发射
        assert live == 'continuous breath without any pause in the'


class TestReanchor:
    def test_history_rewrite_no_dup_no_drop(self):
        """ASR改写已发射区域（历史里加词→词元位置整体漂移）：重锚定后
        不重复不丢词（'We'丢字、'I don't know'重发的实测根因）"""
        m = SentenceMachine()
        feed2(m, 'One two three.')            # 发射，anchor=3
        m.feed('One two three. Four five')
        # 句首被改写成 'Hey one two three'（历史+1词→旧anchor=3指到'three'前）
        out, live, ok = m.feed('Hey one two three. Four five six')
        assert out == []
        assert live == 'Four five six'        # 漂移被重锚定吸收，不重发'one two three'

    def test_reanchor_token_delete(self):
        m = SentenceMachine()
        feed2(m, 'Alpha beta gamma.')         # anchor=3
        m.feed('Alpha beta gamma. Delta')
        # 历史里删词：'beta gamma' → 'gamma'（少1词→anchor后移）
        out, live, ok = m.feed('Alpha gamma. Delta epsilon')
        assert out == []
        assert live == 'Delta epsilon'


class TestEmptyHyp:
    def test_empty_keeps_state(self):
        # 空拍（静音门关闭）：残余冻结照旧，供收敛判停计数
        m = SentenceMachine()
        feed2(m, 'partial sen')
        out, live, ok = m.feed('')
        assert out == [] and live == 'partial sen' and ok == 'partial sen'

    def test_empty_first(self):
        m = SentenceMachine()
        assert m.feed('') == ([], '', '')


class TestReset:
    def test_flush_resets(self):
        m = SentenceMachine()
        m.feed('x y')
        m.flush_all()
        out, live, ok = m.feed('fresh')
        assert out == [] and ok == '' and live == 'fresh'


class TestFlushAll:
    def test_live_tail_harvested(self):
        """强断收割：活文本整段收割（含未一致尾巴），一句不丢"""
        m = SentenceMachine()
        m.feed('abc def ghi')
        m.feed('abc def ghi')
        m.feed('abc def ghi jkl mno')
        out = m.flush_all()
        assert out == ['abc def ghi jkl mno']

    def test_emitted_not_reharvested(self):
        m = SentenceMachine()
        feed2(m, 'One two.')
        m.feed('One two. Three')
        out = m.flush_all()
        assert out == ['Three']               # 已发射的不重复收割

    def test_cjk_tail(self):
        m = SentenceMachine()
        m.feed('讲述一架客机在空中遭遇')
        m.feed('讲述一架客机在空中遭遇发动机故障的故事')
        out = m.flush_all()
        assert '发动机故障的故事' in ''.join(out)


class TestCJK:
    def test_char_level_agree(self):
        # CJK 单字粒度落定（词级会把中文当1词，尾部一改全弃）
        m = SentenceMachine()
        m.feed('今天天气很好我们出去玩')
        out, live, ok = m.feed('今天天气很好我们出去玩吧')
        assert ok == '今天天气很好我们出去玩'

    def test_cjk_detect(self):
        assert is_mostly_cjk('你好世界')
        assert not is_mostly_cjk('hello world')
