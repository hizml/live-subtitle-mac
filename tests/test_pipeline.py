"""管线→显示槽 契约与断句裁剪回归（假识别/假翻译驱动真实线程，无需模型）"""
import contextlib, os, queue, sys, threading, time
from types import SimpleNamespace
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
from livesub import pipeline as P
from livesub.pipeline import PauseSampler
from livesub.slots import DisplaySlots

SR = P.SR
FOREVER = 1e9


class FakeASR:
    """按调用次序吐出预设假设；用完后重复最后一条"""
    def __init__(self, script):
        self.script, self.calls = list(script), 0

    def __call__(self, _seg):
        self.calls += 1
        return self.script[min(self.calls - 1, len(self.script) - 1)]


class FakeMT:
    def __init__(self, tag='译'):
        self.target, self.tag, self.calls = 'Chinese', tag, []

    def __call__(self, text):
        self.calls.append(text)
        return f'{self.tag}[{text}]'


def make_pipe(monkeypatch, **tuning):
    monkeypatch.setattr(P, 'load_config', lambda: {})   # 不读用户配置
    args = SimpleNamespace(log=None, mt='2B', asr='fake', to='Chinese', mt_engine='local',
                           api_base=None, api_key=None, api_model=None)
    pipe = P.Pipeline(args, queue.Queue())
    for k, v in dict(tick_sec=0.005, converge_clause_sec=0.06, converge_tail_sec=0.06,
                     converge_force_sec=0.2, pending_settle_sec=0.02).items():
        setattr(pipe.T, k, v)
    for k, v in tuning.items():
        setattr(pipe.T, k, v)
    pipe._reset_session_state()                   # 与 _start_sync 同样地初始化会话状态
    return pipe


def speak_setup(pipe, script, seconds=2):
    """一句已经说了 seconds 秒的音频，说话人此刻有声"""
    pipe._utt = np.zeros(SR * seconds, np.int16)
    pipe._last_loud = time.time()
    pipe.asr = FakeASR(script)


class Screen:
    """复刻 overlay.Poller 对消息的处理（不经 AppKit）：按管线真实元组喂显示槽"""

    def __init__(self):
        self.slots = DisplaySlots(min_dwell_sec=0.05)
        self.events = []

    def drain(self, ui_q):
        while True:
            try:
                kind, o, t, seq = ui_q.get_nowait()
            except queue.Empty:
                break
            self.events.append((kind, o, t, seq))
            if kind in ('state', 'state_soft'):
                if kind == 'state':
                    self.slots.state_reset()
                continue
            self.slots.feed(kind, seq, o, t)
        self.slots.advance()
        return self.slots.lines()

    def of(self, kind):
        return [e for e in self.events if e[0] == kind]


@contextlib.contextmanager
def running(pipe):
    pipe.running = True
    threads = [threading.Thread(target=pipe._partial_worker, daemon=True),
               threading.Thread(target=pipe._mt_worker, daemon=True)]
    for t in threads:
        t.start()
    try:
        yield pipe
    finally:
        pipe.running = False


def wait_until(pred, timeout=5.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.01)
    return False


# ─── 契约：管线投递 → 显示槽 ───

def test_refine_translation_reaches_display(monkeypatch):
    """P0 回归：精修译文必须经管线真实投递格式落进显示槽的 zh_final。
    曾错放在 o 位而显示层读 t 位 → zh_final 恒空、精修从未上屏、无跟译的句子卡满 15s 保险丝；
    39 条单测全绿是因为测试自己用 t= 喂，绕过了管线"""
    pipe = make_pipe(monkeypatch, force_flush_sec=FOREVER, silence_flush_sec=FOREVER,
                     loud_gate_sec=FOREVER)
    speak_setup(pipe, ['Hello wor', 'Hello world.', 'Hello world.', 'Hello world. Next'])
    pipe.mt, pipe.mt_fast = FakeMT('精'), FakeMT('快')
    scr = Screen()
    with running(pipe):
        # 等到：精修到达 且 下一句的流式残句已入槽（滚动门要求后一句存在）
        assert wait_until(lambda: scr.drain(pipe.ui_q) and scr.of('fzh')
                          and any(e[3] == 2 for e in scr.of('pen')))
    assert scr.of('fzh')[0] == ('fzh', '', '精[Hello world.]', 1)     # 译文在 t 位
    assert scr.slots.slots[1]['zh_partial'] == '快[Hello world.]'     # 跟译归跟译
    assert scr.slots.slots[1]['zh_final'] == '精[Hello world.]'       # 精修确实进了槽
    assert scr.slots.disp == 2                                        # 中文就位 → 放行滚动
    assert (scr.slots.lines()['pe'], scr.slots.lines()['pz']) == ('Hello world.', '精[Hello world.]')


def test_retracted_partial_clears_pending_slot(monkeypatch):
    """ASR 整体撤回流式残句（'A. B' → 'A.'）：屏上那份残句必须清掉，不能留成"下一句" """
    pipe = make_pipe(monkeypatch, force_flush_sec=FOREVER, silence_flush_sec=FOREVER,
                     loud_gate_sec=FOREVER)
    speak_setup(pipe, ['A. B', 'A. B', 'A.'])
    pipe.mt = pipe.mt_fast = FakeMT()
    scr = Screen()
    with running(pipe):
        assert wait_until(lambda: scr.drain(pipe.ui_q) and scr.of('pclear'))
    assert [e for e in scr.of('pen') if e[3] == 2][0][1] == 'B'       # 残句确实上过屏
    assert scr.of('pclear')[0][3] == 2
    scr.drain(pipe.ui_q)
    assert scr.slots.slots.get(2) is None


def test_same_model_refine_reuses_fast_translation(monkeypatch):
    """全程 2B：跟译层就是精修层。跟译已翻过一字不差的同一段文本时不再重算"""
    pipe = make_pipe(monkeypatch)
    mt = FakeMT()
    pipe.mt = pipe.mt_fast = mt
    threading.Thread(target=pipe._mt_worker, daemon=True).start()
    pipe._fast_done[7] = ('A b.', '译[A b.]')
    pipe.sent_q.put(('A b.', 7))
    assert pipe.ui_q.get(timeout=5) == ('fzh', '', '译[A b.]', 7)
    assert mt.calls == []                                            # 没占 GPU 重算
    pipe._fast_done[8] = ('A b', '译[A b]')                          # 源文本不同（残句）
    pipe.sent_q.put(('A b.', 8))
    assert pipe.ui_q.get(timeout=5) == ('fzh', '', '译[A b.]', 8)
    assert mt.calls == ['A b.']                                      # 照常翻译


def test_api_mode_refine_does_not_wait_for_gpu(monkeypatch):
    """API 翻译不占 GPU 锁：识别在跑也不该让路（旧版 lk is not _nullctx() 恒真，白等 1s）"""
    pipe = make_pipe(monkeypatch)
    pipe.args.mt_engine = 'api'
    pipe.mt, pipe.mt_fast = FakeMT('api'), None
    pipe._stream_waiting = 1                                         # 模拟识别正占着锁
    threading.Thread(target=pipe._mt_worker, daemon=True).start()
    t0 = time.time()
    pipe.sent_q.put(('Hello.', 1))
    assert pipe.ui_q.get(timeout=5) == ('fzh', '', 'api[Hello.]', 1)
    assert time.time() - t0 < 0.6


# ─── 断句后重新开窗：不丢识别滞后里的词 ───

def test_forced_flush_keeps_words_the_hypothesis_has_not_heard(monkeypatch):
    """强制断句砍在说话中：识别调用有耗时，调用期间说出的词只存在于音频缓冲里。
    旧版收段后一律只留 reset_tail(0.1s)，这些词直接丢（实测 160 词丢 11 词）"""
    pipe = make_pipe(monkeypatch, force_flush_sec=1.5, silence_flush_sec=FOREVER,
                     loud_gate_sec=FOREVER, converge_clause_sec=FOREVER,
                     converge_tail_sec=FOREVER, converge_force_sec=FOREVER)
    CH = 320                     # 20ms 一块；块号写进采样值，识别端据此知道听到的是哪一段
    stop = threading.Event()

    def capture():               # 采集线程：实时灌音频，说话人一直在说
        c = 0
        while not stop.is_set():
            with pipe._live_lock:
                pipe._utt = np.concatenate((pipe._utt, np.full(CH, (c + 1) * 20, np.int16)))
                pipe._since_asr += CH
            pipe._last_loud = time.time()
            c += 1
            time.sleep(0.02)

    def asr(seg):                # 每 0.2s 一个词；一个词归"听到它中点"的那次调用
        time.sleep(0.3)          # 识别耗时 = 假设滞后于嘴的时间
        c0 = int(round(float(seg[0]) * 32768 / 20)) - 1
        t0, t1 = c0 * 0.02, c0 * 0.02 + len(seg) / SR
        return ' '.join(f'w{b}' for b in range(int(t1 / 0.2) + 1) if t0 <= 0.2 * b + 0.1 < t1)

    pipe.asr = asr
    pipe.mt = pipe.mt_fast = FakeMT()
    scr = Screen()
    thr = threading.Thread(target=capture, daemon=True)
    thr.start()
    try:
        with running(pipe):
            assert wait_until(lambda: scr.drain(pipe.ui_q) and len(scr.of('fen')) >= 2, timeout=12)
    finally:
        stop.set()
        thr.join(timeout=2)
    scr.drain(pipe.ui_q)
    words = ' '.join(e[1] for e in scr.of('fen')).split()
    assert len(words) >= 10                                          # 至少跨过两次强制断句
    assert words == [f'w{i}' for i in range(len(words))]             # 不丢不重


def test_forced_flush_decided_on_live_length_not_stale_tick_start(monkeypatch):
    """识别调用可能占 1-2s，期间音频照涨。强断若按拍首采的长度判定，缓冲会一路顶到
    上限开始滑动（假设起点漂移）——必须在识别之后取实时长度"""
    pipe = make_pipe(monkeypatch, force_flush_sec=1.5, silence_flush_sec=FOREVER, loud_gate_sec=FOREVER)
    pipe._utt = np.zeros(int(SR * 1.2), np.int16)          # 拍首：还没到 12s 线（这里是 1.5s）
    pipe._last_loud = time.time()

    class ASR(FakeASR):
        def __call__(self, seg):
            with pipe._live_lock:                           # 识别期间又进了 0.5s 音频
                pipe._utt = np.concatenate((pipe._utt, np.zeros(int(SR * 0.5), np.int16)))
                pipe._since_asr += int(SR * 0.5)
            return super().__call__(seg)

    pipe.asr = ASR(['A b c'])
    pipe.mt = pipe.mt_fast = FakeMT()
    scr = Screen()
    with running(pipe):
        assert wait_until(lambda: scr.drain(pipe.ui_q) and scr.of('fen'))
        time.sleep(0.3)                                    # 给"多跑一拍"的机会
    assert pipe.asr.calls == 1                             # 识别一拍就强断，不必等下一拍拍首才发现超线
    assert pipe._utt_len() == int(SR * pipe.T.reset_tail_sec)


def test_silent_idle_buffer_is_left_alone_below_asr_threshold(monkeypatch):
    """停顿期间缓冲没攒到 min_utt 就不必裁（每拍都裁纯属空转）"""
    pipe = make_pipe(monkeypatch)
    pipe._utt = np.zeros(int(SR * 0.5), np.int16)
    pipe._last_loud = time.time() - 2.5
    pipe.asr = FakeASR([''])
    with running(pipe):
        time.sleep(0.3)
    assert pipe._utt_len() == int(SR * 0.5)


def test_reopen_window_keeps_audio_the_hypothesis_has_not_heard(monkeypatch):
    pipe = make_pipe(monkeypatch)
    now = time.time()
    pipe._utt = np.zeros(SR * 3, np.int16)
    pipe._since_asr = SR // 2            # 识别截止之后又进了 0.5s
    pipe._asr_t0 = now - 0.1             # 假设的音频截止点
    pipe._last_loud = now                # 截止之后仍有声：说话人在继续
    pipe._reopen_window()
    assert len(pipe._utt) == SR // 2     # 那一段原样留给下一窗，一采样不多（多了会重复词）
    assert pipe._since_asr == SR // 2 and pipe._asr_t0 == 0.0


def test_reopen_window_paused_speaker_keeps_only_tail(monkeypatch):
    pipe = make_pipe(monkeypatch)
    now = time.time()
    pipe._utt = np.zeros(SR * 3, np.int16)
    pipe._since_asr = SR // 2
    pipe._asr_t0 = now - 0.1
    pipe._last_loud = now - 0.5          # 声音在截止点之前：假设已听完全部语音
    pipe._reopen_window()
    assert len(pipe._utt) == int(SR * pipe.T.reset_tail_sec)


def test_silent_tail_trims_buffer_so_forced_flush_timer_restarts(monkeypatch):
    """停顿收尾：待发文本已空且停顿达静音阈值 → 裁掉缓冲重新开窗。
    不裁的话强制断句按缓冲墙钟计时，把停顿也算进去，停顿后的下一句提前被砍"""
    pipe = make_pipe(monkeypatch)
    pipe._utt = np.zeros(SR * 5, np.int16)        # 5s 已经发完的旧音频
    pipe._last_loud = time.time() - 2.5           # 说话人已停 2.5s（静音阈值 1.2s；识别门已关）
    pipe.asr = FakeASR([''])
    pipe.machine.feed('Old sentence.')            # 句子机里留着上一句的视图
    with running(pipe):
        assert wait_until(lambda: len(pipe._utt) == int(SR * pipe.T.reset_tail_sec))
    assert pipe.machine._view is None             # 缓冲起点变了，一致性参照必须一起清


# ─── 静音阈值的数据来源：真实停顿全长 ───

def test_pause_length_sampled_only_when_speech_resumes(monkeypatch):
    """旧法在收段那一刻就记"距上次有声多久"——量到的是收敛耗时，不是停顿"""
    pipe = make_pipe(monkeypatch, force_flush_sec=FOREVER, silence_flush_sec=FOREVER)
    speak_setup(pipe, ['Hello world.', 'Hello world.'])
    pipe._last_loud = time.time() - 0.5           # 句尾已停 0.5s；识别门（2s）还开着
    pipe.mt = pipe.mt_fast = FakeMT()
    scr = Screen()
    with running(pipe):
        assert wait_until(lambda: scr.drain(pipe.ui_q) and scr.of('fen'))
        assert pipe._pauses.samples == []         # 停顿还没结束：不许出样本
        pipe._last_loud = time.time()             # 停够之后再次开口
        assert wait_until(lambda: pipe._pauses.samples)
    assert 0.5 < pipe._pauses.samples[0] < 3.0


def test_pause_measured_in_full_only_after_speech_resumes():
    p = PauseSampler(min_gap=0.3)
    p.arm(100.0, 99.0)
    assert p.samples == [] and p._start == 99.0   # 收段时已停 1s → 只开始计时
    p.observe(99.0)                               # 没有新的有声
    assert p.samples == []
    p.observe(102.5)                              # 3.5s 后才再开口 → 停顿全长 3.5s
    assert p.samples == [3.5]
    p.observe(103.0)                              # 没有新的停顿在量
    assert p.samples == [3.5]


def test_pause_not_armed_while_speaker_still_talking():
    p = PauseSampler(min_gap=0.3)
    p.arm(100.0, 99.9)                            # 收段时说话人还在说（强制断句）
    p.observe(101.0)
    assert p.samples == []


def test_long_breaks_are_clipped_so_median_stays_about_sentence_pauses():
    """视频里的长间歇（换场景、暂停）对"句尾停顿多长"没有更多信息：按限幅上界计，
    否则两次正常句尾停顿之后来一次换场景，中位数就被带偏到上限"""
    p = PauseSampler(min_gap=0.3, clip=2.0)
    t = 100.0
    for length in (1.9, 1.8, 23.8, 5.8):        # 两次正常句尾停顿 + 换场景 + 暂停
        p.arm(t + 1.0, t)                       # 说话人在 t 停下，1s 后收段
        p.observe(t + length)                   # 停了 length 秒才再开口
        t += length + 5.0
    assert p.samples == pytest.approx([1.9, 1.8, 2.0, 2.0])


def test_pause_window_keeps_recent():
    p = PauseSampler(min_gap=0.3, keep=3)
    for i in range(5):
        p.arm(10 * i + 1, 10 * i)
        p.observe(10 * i + 1.5)
    assert p.samples == [1.5, 1.5, 1.5]


@pytest.mark.parametrize('samples,expect', [
    ([], 1.2),          # 样本不足：手调默认
    ([1.0] * 3, 0.8),   # 中位 1.0 × 0.8
    ([2.5] * 3, 2.0),   # 限幅上限
    ([0.2] * 3, 0.8),   # 限幅下限：再快的说话人也不在换气处剁句
])
def test_silence_threshold_from_measured_pauses(monkeypatch, samples, expect):
    pipe = make_pipe(monkeypatch)
    pipe._pauses.samples = list(samples)
    assert pipe._sil_flush_sec() == pytest.approx(expect)
