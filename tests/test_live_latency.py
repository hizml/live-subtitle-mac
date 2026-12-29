"""实时性回归：新语音与已到达的译文均不能被慢任务阻塞。"""
import threading
import time

import numpy as np

from test_pipeline import make_pipe, speak_setup, wait_until, FakeMT, SR
from livesub.slots import DisplaySlots


def test_ready_translation_not_hidden_behind_slow_previous():
    slots = DisplaySlots()
    slots.feed('fen', 1, 'Yesterday.')
    slots.feed('pen', 2, 'Today', 1)
    slots.feed('pzh', 2, 1, '今天')
    slots.advance()
    assert slots.lines()['cz'] == '今天'
    slots.feed('fzh', 1, '', '昨天。')
    assert slots.lines()['pz'] == '昨天。'


def test_slow_final_translations_do_not_pause_asr(monkeypatch):
    p = make_pipe(monkeypatch)
    speak_setup(p, ['Today'])
    p.args.mt_engine = 'api'
    for n in range(3):
        p.sent_q.put(('Yesterday', n))
    p.running = True
    threading.Thread(target=p._partial_worker, daemon=True).start()
    try:
        assert wait_until(lambda: p.asr.calls > 0, timeout=0.3)
    finally:
        p.running = False


def test_asr_uses_audio_arriving_during_gpu_wait(monkeypatch):
    p = make_pipe(monkeypatch)
    speak_setup(p, ['Today'])
    observed = []
    p.asr = lambda pcm: observed.append(len(pcm)) or 'Today'
    p.running = True
    try:
        with p._gpu_lock:
            threading.Thread(target=p._partial_worker, daemon=True).start()
            assert wait_until(lambda: p._stream_waiting > 0)
            with p._live_lock:
                p._utt = np.zeros(3 * SR, np.int16)
                p._since_asr += SR
        assert wait_until(lambda: observed)
        assert observed[0] == 3 * SR
    finally:
        p.running = False


def test_preview_does_not_translate_the_next_sentence_twice(monkeypatch):
    p = make_pipe(monkeypatch)
    p.mt = p.mt_fast = FakeMT()
    p._apply_hypothesis('Close the window. Please')
    assert p.ui_q.get(timeout=1)[1] == 'Close the window.'
    assert p.ui_q.get(timeout=1)[2] == '译[Close the window.]'
    p._apply_hypothesis('Close the window, please turn left.')
    assert p.ui_q.get(timeout=1)[1] == 'Close the window, please turn left.'


def test_confirmed_pause_retains_new_speech(monkeypatch):
    p = make_pipe(monkeypatch, force_flush_sec=3)
    p.running = True
    speak_setup(p, ['Hello.', 'Hello. This is our next'], seconds=2)
    p._utt[:-SR//10] = 2000
    p._apply_hypothesis(p._recognize(p._gen))
    p._utt = np.concatenate([p._utt, np.full(SR+100, 3100, np.int16)])
    p._apply_hypothesis(p._recognize(p._gen))
    assert p._utt_len() >= SR+100
    assert p.machine.feed('This is our next sentence.')[1] == 'This is our next sentence.'
    assert p.sent_q.qsize() == 1


def test_recognition_finishes_unheard_speech_after_audio_gate(monkeypatch):
    p = make_pipe(monkeypatch)
    speak_setup(p, ['Finish.'])
    p._asr_t0 = time.time() - 6
    p._last_loud = time.time() - 3
    p._since_asr = SR
    p.running = True
    assert p._recognize(p._gen) == 'Finish.'
    assert p._recognize(p._gen) == ''


def test_long_clause_final_translation_matches_one_slot(monkeypatch):
    p = make_pipe(monkeypatch, force_flush_sec=1.5)
    text = 'If you look through the window on your left, you can see the old bridge.'
    speak_setup(p, [text])
    p.mt = p.mt_fast = FakeMT()
    p._apply_hypothesis(text)
    assert p.sent_q.qsize() == 1
    assert p.sent_q.get()[0] == text


def test_pending_work_coalesces_to_latest(monkeypatch):
    p = make_pipe(monkeypatch)
    started, release = threading.Event(), threading.Event()

    class Slow(FakeMT):
        def __call__(self, text):
            started.set()
            release.wait(timeout=1)
            return super().__call__(text)

    p.mt = p.mt_fast = Slow()
    p._apply_hypothesis('We')
    assert started.wait(timeout=1)
    p._apply_hypothesis('We carry')
    p._apply_hypothesis('We carry luggage')
    release.set()
    assert wait_until(lambda: len(p.mt.calls) >= 2)
    assert p.mt.calls == ['We', 'We carry luggage']


def test_confirmed_gap_before_next_words_reopens_window(monkeypatch):
    p = make_pipe(monkeypatch)
    p.running = True
    speak_setup(p, ['Thanks.', 'Thanks.'])
    p._utt[:SR] = 1500
    p._apply_hypothesis(p._recognize(p._gen))
    # A natural pause ends the sentence. New audio arrives while confirmation runs.
    p._utt = np.concatenate((p._utt, np.full(SR//3, 1600, np.int16)))
    p._apply_hypothesis(p._recognize(p._gen))
    assert SR//3 <= p._utt_len() <= SR//3 + int(SR*p.T.reset_tail_sec)
    assert p.machine.anchor == 0


def test_pause_between_asr_samples_is_not_missed(monkeypatch):
    """推理间隙的句末静音不一定正好落在取样时刻。后句第一个短词应完整保留。"""
    p = make_pipe(monkeypatch)
    p.running = True
    speak_setup(p, ['Water.', 'Water. My sister'])
    p._utt[:] = 1700
    gap = int(SR * p.T.reset_tail_sec)
    p._utt[-2*gap:-gap] = 0
    p._apply_hypothesis(p._recognize(p._gen))
    p._utt = np.concatenate((p._utt, np.full(SR//2, 1600, np.int16)))
    p._apply_hypothesis(p._recognize(p._gen))
    assert SR//2 + gap <= p._utt_len() <= SR//2 + gap*2
    assert p.machine.feed('My sister works.')[1] == 'My sister works.'
