"""会话边界与断句重锚定回归（假识别/假翻译驱动真实线程，无需模型、不碰采集）。

两类线上问题的稳定复现：
A. 停止再开始：上一会话在飞的翻译结果（精修 fzh / 跟译 pzh）串进新会话的句槽。
   精修线程与跟译线程都是常驻的，在飞的 (text, sseq) 和排队积压不随会话复位作废，
   而复位把 _sseq 归零 → 新会话句号与旧请求句号撞车 → 旧译文贴到新英文下面。
B. 断句机重锚定：识别改写了已发射句子的末尾词，下一句又以同一个词开头 →
   _realign 拿缩短到 1 词的尾巴在 +1 位找到下一句句头 → 锚点越过它 →
   下一句被吃掉句头，下一句只有一个词时整句被吞、永不发射。

harness 与 tests/test_pipeline.py 同款：Pipeline 真实线程 + 管线真实元组
(kind, o, t, seq) → 复刻 overlay.Poller 的 Screen → DisplaySlots。
"""
import threading
import time

import numpy as np

from test_pipeline import (FOREVER, FakeMT, Screen as PipelineScreen,
                           make_pipe as base_pipe, running, speak_setup as speak, wait_until)
from test_sentence import feed2
from livesub.sentence import SentenceMachine
from livesub.parakeet import Parakeet


class SlowMT(FakeMT):
    """模拟一直占用 GPU 的慢翻译，放行后才能开始下一次推理。"""

    def __init__(self, tag, *stuck):
        super().__init__(tag)
        self._gates = {t: threading.Event() for t in stuck}

    def __call__(self, text):
        zh = super().__call__(text)
        g = self._gates.get(text)
        if g is not None:
            g.wait(timeout=10)
        return zh

    def release(self, *texts):
        for t in (texts or self._gates):
            self._gates[t].set()


def make_pipe(monkeypatch):
    return base_pipe(monkeypatch, loud_gate_sec=FOREVER, silence_flush_sec=FOREVER,
                     converge_clause_sec=FOREVER, converge_tail_sec=FOREVER,
                     converge_force_sec=FOREVER)


def stream(pipe, pieces):
    # Core ML 识别可在旧翻译持有 GPU 锁时继续产生新会话的字幕。
    engine = object.__new__(Parakeet)
    engine.feed = lambda pcm: pieces
    with pipe._session:
        pipe._utt = np.zeros(2560, np.int16)
        pipe._since_asr = len(pipe._utt)
        pipe._last_loud = time.time()
        pipe.asr = engine


def restart(pipe, script=None):
    """停止 → 再开始。复刻菜单 toggle: → Pipeline.stop / _start_sync 尾部的会话边界
    （_reset_session_state → state('🎤 监听中…') → running），不含模型加载与采集助手"""
    pipe._remove_capture_agent = lambda: None
    pipe.stop()
    pipe._reset_session_state()
    pipe.state('🎤 监听中…')
    if script:
        speak(pipe, script)
    pipe.running = True


def ticks(pipe, n):
    """等句子机再走 n 拍（以识别调用次数为拍钟；有声时每拍必识别）"""
    target = pipe.asr.calls + n
    return wait_until(lambda: pipe.asr.calls >= target)


class Screen(PipelineScreen):
    def of(self, kind, text=None, seq=None):
        """事件筛选：text 匹配 o 位或 t 位"""
        return [e for e in self.events if e[0] == kind and (seq is None or e[3] == seq)
                and (text is None or text in (e[1], e[2]))]


# ─── A. 停止再开始：旧会话在飞的翻译结果串进新会话 ───

def test_restart_old_refine_result_must_not_land_on_new_sentence(monkeypatch):
    """上一会话的精修仍在占用 GPU，队列里还排着一句；用户停止再开始。
    新会话第一句定格到槽 1（_sseq 归零后与旧请求同号）后旧结果才返回 →
    旧译文贴到新英文下面（旧版实测）。新会话自己的精修没到之前，屏上必须是
    新会话的跟译或空，绝不能是旧会话的译文"""
    pipe = make_pipe(monkeypatch)
    pipe.mt = SlowMT('精', 'Old one.', 'New one.')   # 旧第一句卡住；新第一句也卡住锁住现场
    pipe.mt_fast = FakeMT('快')
    scr = Screen()
    try:
        with running(pipe):
            stream(pipe, ['▁Old', '▁one.', None, '▁Old', '▁two.', None])
            assert wait_until(lambda: scr.drain(pipe.ui_q)
                              and [e[1] for e in scr.of('fen')] == ['Old one.', 'Old two.'])
            assert wait_until(lambda: 'Old one.' in pipe.mt.calls)   # 精修在飞，'Old two.' 在排队
            restart(pipe)
            stream(pipe, ['▁New', '▁one.', None, '▁New', '▁two', '▁'])
            assert wait_until(lambda: scr.drain(pipe.ui_q) and scr.of('fen', 'New one.')
                              and scr.of('pen', 'New two'))           # 新会话：句1 定格、句2 流式中
            pipe.mt.release('Old one.')
            assert wait_until(lambda: 'New one.' in pipe.mt.calls)
            assert 'Old two.' not in pipe.mt.calls
            shown = scr.drain(pipe.ui_q)
            zh1 = scr.slots.slots[1].get('zh_final', '')
            zh2 = scr.slots.slots[2].get('zh_final', '')
            assert 'Old' not in zh1, f'旧会话精修贴到了新句 1: {zh1!r}  事件 {scr.of("fzh")}'
            assert 'Old' not in zh2, f'旧会话积压贴到了新句 2: {zh2!r}  事件 {scr.of("fzh")}'
            assert 'Old' not in shown['cz'] and 'Old' not in shown['pz'], shown
            pipe.mt.release('New one.')                                # 新会话自己的译文照常到达
            assert wait_until(lambda: scr.drain(pipe.ui_q)
                              and scr.slots.slots[1].get('zh_final') == '精[New one.]')
    finally:
        pipe.mt.release()


def test_restart_old_streaming_result_must_not_land_on_new_partial(monkeypatch):
    """切换会话后，上次未完成的跟译不能覆盖同一槽号的新字幕。"""
    pipe = make_pipe(monkeypatch)
    pipe.mt = FakeMT('精')
    pipe.mt_fast = SlowMT('快', 'Old partial words', 'Fresh words here')
    scr = Screen()
    try:
        with running(pipe):
            stream(pipe, ['▁Old', '▁partial', '▁words', '▁'])
            assert wait_until(lambda: scr.drain(pipe.ui_q)
                              and 'Old partial words' in pipe.mt_fast.calls)
            old_done = pipe._inflight[1]
            restart(pipe)
            stream(pipe, ['▁Fresh', '▁words', '▁here', '▁'])
            assert wait_until(lambda: scr.drain(pipe.ui_q) and scr.of('pen', 'Fresh words here'))
            pipe.mt_fast.release('Old partial words')           # 旧跟译这时才返回
            assert old_done.wait(timeout=5)
            assert wait_until(lambda: 'Fresh words here' in pipe.mt_fast.calls)
            shown = scr.drain(pipe.ui_q)
            assert shown['ce'] == 'Fresh words here …'
            assert 'Old' not in shown['cz'], f'旧会话跟译贴到了新残句下: {shown["cz"]!r}'
            pipe.mt_fast.release('Fresh words here')
            assert wait_until(lambda: scr.drain(pipe.ui_q)['cz'] == '快[Fresh words here]')
    finally:
        pipe.mt_fast.release()


def test_restart_without_in_flight_work_is_clean(monkeypatch):
    """对照：在飞结果都落定后再停止→开始，新会话链路干净——串线的唯一来源是
    在飞/积压的旧结果，复位本身没问题"""
    pipe = make_pipe(monkeypatch)
    pipe.mt, pipe.mt_fast = FakeMT('精'), FakeMT('快')
    scr = Screen()
    with running(pipe):
        speak(pipe, ['Old one.', 'Old one.', 'Old one. Old two.', 'Old one. Old two.'])
        assert wait_until(lambda: scr.drain(pipe.ui_q) and len(scr.of('fzh')) == 2)
        restart(pipe, ['New one.', 'New one.', 'New one. New two'])
        assert wait_until(lambda: scr.drain(pipe.ui_q)
                          and scr.slots.slots.get(1, {}).get('zh_final'))
        assert ticks(pipe, 3)
        scr.drain(pipe.ui_q)
        # 下一句已有跟译时，第一句可能已在上行；验证真实可见性。
        assert '精[New one.]' in (scr.slots.lines()['cz'], scr.slots.lines()['pz'])
        assert scr.slots.slots[1]['en_final'] == 'New one.'
        assert scr.slots.slots[1]['zh_final'] == '精[New one.]'
        assert 'Old' not in str(scr.slots.slots)


# ─── B. 断句机：前句末尾被识别改写，下一句同词开头 → 锚点越界吃掉下一句 ───

def test_rewritten_tail_word_must_not_eat_next_sentence_head():
    """'This is a test.' 已发射；识别把末尾 test 改写成 text，下一句 'Test passed.'
    以同一个词开头。旧版：下一句只剩 'passed.'"""
    m = SentenceMachine()
    assert feed2(m, 'This is a test.') == (['This is a test.'], '', '')
    out, live, ok = m.feed('This is a text. Test passed.')
    assert live == 'Test passed.'            # 旧版：'passed.'
    out, live, ok = m.feed('This is a text. Test passed.')
    assert out == ['Test passed.']           # 旧版：['passed.']


def test_rewritten_tail_must_not_swallow_whole_next_sentence():
    """同上但下一句只有一个词：旧版锚点越过它后活文本为空 → 'Test.' 整句被吞，永不发射"""
    m = SentenceMachine()
    assert feed2(m, 'The test.') == (['The test.'], '', '')
    m.feed('The text. Test.')
    out, live, ok = m.feed('The text. Test.')
    assert out == ['Test.']                  # 旧版：[]


def test_rewritten_tail_cjk_must_not_eat_next_sentence_head():
    """中文按字落定同理：'测试'→'考试'，下一句 '测试通过。' 旧版只剩 '通过。'"""
    m = SentenceMachine()
    assert feed2(m, '这是测试。') == (['这是测试。'], '', '')
    m.feed('这是考试。测试通过。')
    out, live, ok = m.feed('这是考试。测试通过。')
    assert out == ['测试通过。']               # 旧版：['通过。']


def test_rewritten_tail_without_repeated_word_is_fine():
    """对照：末尾被改写但下一句不以原词开头 → 尾巴对不上、锚点原位不动，不丢不重"""
    m = SentenceMachine()
    assert feed2(m, 'This is a test.') == (['This is a test.'], '', '')
    out, live, ok = m.feed('This is a text. Passed.')
    assert live == 'Passed.'
    out, live, ok = m.feed('This is a text. Passed.')
    assert out == ['Passed.']


def test_pipeline_next_sentence_survives_tail_rewrite(monkeypatch):
    """走真实管线：识别剧本第 3 拍起改写前句末尾并接同词开头的下一句。
    fen 消息必须两句都在（旧版：第二句整句被吞，只有 ['The test.']）"""
    pipe = make_pipe(monkeypatch)
    pipe.mt = pipe.mt_fast = FakeMT()
    scr = Screen()
    with running(pipe):
        speak(pipe, ['The test.', 'The test.', 'The text. Test.'])
        assert ticks(pipe, 10)                # 剧本播完再稳几拍
        scr.drain(pipe.ui_q)
    assert [e[1] for e in scr.of('fen')] == ['The test.', 'Test.']


def test_pipeline_next_sentence_head_survives_tail_rewrite(monkeypatch):
    """同上，下一句两个词：旧版第二句只剩 'passed.'"""
    pipe = make_pipe(monkeypatch)
    pipe.mt = pipe.mt_fast = FakeMT()
    scr = Screen()
    with running(pipe):
        speak(pipe, ['This is a test.', 'This is a test.', 'This is a text. Test passed.'])
        assert ticks(pipe, 10)
        scr.drain(pipe.ui_q)
    assert [e[1] for e in scr.of('fen')] == ['This is a test.', 'Test passed.']
