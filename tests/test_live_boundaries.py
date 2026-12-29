"""Exercise incremental hypotheses through the live pipeline, including its audio boundary."""
import time
import pytest
import numpy as np
from test_pipeline import make_pipe, speak_setup, SR, FakeMT, wait_until
from livesub.sentence import SentenceMachine


def live(monkeypatch, script):
    pipe = make_pipe(monkeypatch, converge_tail_sec=1.3, converge_clause_sec=.8)
    pipe.running = True
    speak_setup(pipe, script)
    pipe._utt[:] = 2400
    return pipe


def tick(pipe):
    pipe._last_loud = time.time()
    pipe._apply_hypothesis(pipe._recognize(pipe._gen))


def test_trailing_period_is_not_fixed_during_speech(monkeypatch):
    a = 'We are always.'
    b = 'We are always, simply.'
    c = 'We are always, simply, friends.'
    p = live(monkeypatch, [a, a, b, b, c, c, c + ' Today'])
    for _ in range(6):
        tick(p)
    assert p.sent_q.empty()
    assert p.machine.preview() == c
    tick(p)
    assert p.sent_q.qsize() == 1
    assert p.sent_q.get_nowait()[0] == c


def test_real_pause_still_commits_without_more_words(monkeypatch):
    p = live(monkeypatch, ['Hello.', 'Hello.'])
    tick(p)
    p._utt[-SR:] = 0
    p._last_loud = time.time() - 1
    p._apply_hypothesis(p._recognize(p._gen))
    assert p.sent_q.get_nowait()[0] == 'Hello.'


@pytest.mark.parametrize('text', ['Dr. Brown arrived.', 'The U.S. market closed.', 'Meet at 9 a.m. today.',
                                  'Try example.org for details.', 'It costs 3.14 dollars.'])
def test_english_periods(text):
    sm = SentenceMachine()
    sm.feed(text)
    assert sm.preview() == text
    assert sm.feed(text)[0] == [text]


def test_preserve_intentional_repetition(monkeypatch):
    p = live(monkeypatch, ['Yes. Yes. Next', 'Yes. Yes. Next'])
    tick(p)
    tick(p)
    assert [p.sent_q.get_nowait()[0] for _ in range(2)] == ['Yes.', 'Yes.']


def test_cosmetic_changes_do_not_retranslate(monkeypatch):
    p = make_pipe(monkeypatch)
    p.mt = p.mt_fast = FakeMT()
    p._apply_hypothesis('We can see')
    assert wait_until(lambda: p._inflight is None)
    p._apply_hypothesis('We can see.')
    assert wait_until(lambda: p._inflight is None)
    assert p.mt.calls == ['We can see']


def test_skip_obsolete_preview_that_never_started(monkeypatch):
    p = make_pipe(monkeypatch)
    p.mt = p.mt_fast = FakeMT()
    with p._gpu_lock:
        p._apply_hypothesis('The city')
        assert wait_until(lambda: p._stream_waiting > 0)
        p._apply_hypothesis('The city is quiet')
    assert wait_until(lambda: p._inflight is None)
    assert p.mt.calls == ['The city is quiet']


def test_last_increment_is_not_lost(monkeypatch):
    p = make_pipe(monkeypatch)
    p.mt = p.mt_fast = FakeMT()
    old, new = 'It was a very quiet', 'It was a very quiet morning'
    p._apply_hypothesis(old)
    assert wait_until(lambda: not p._inflight)
    p._apply_hypothesis(new)
    assert p.mt.calls == [old]
    p._preview_at -= 2
    p._apply_hypothesis(new)
    assert wait_until(lambda: p.mt.calls == [old, new])


def test_switch_asr_retains_mt_and_preferences(monkeypatch):
    from livesub import pipeline as P
    from livesub.models import LITE_ASR
    p = live(monkeypatch, ['Test.'])
    mt = p.mt = p.mt_fast = FakeMT()
    cfg = {'to':'German'}
    monkeypatch.setattr(P,'load_config',lambda: cfg.copy())
    monkeypatch.setattr(P,'save_config',cfg.update)
    monkeypatch.setattr(p,'_remove_capture_agent',lambda: None)
    assert p.switch_asr(LITE_ASR)
    assert not p.running and p.asr is None and p.mt is mt
    assert p.args.asr == LITE_ASR and cfg == {'to':'German','asr':LITE_ASR}


def test_post_cut_silence_cannot_generate_another_sentence(monkeypatch):
    p = live(monkeypatch, ['Good night.', 'Good night.', 'The.'])
    p._utt[-SR:] = 0
    p._last_loud = time.time() - 1
    p._apply_hypothesis(p._recognize(p._gen))
    p._utt = np.concatenate((p._utt, np.zeros(SR, np.int16)))
    p._apply_hypothesis(p._recognize(p._gen))
    assert p.sent_q.qsize() == 1
    assert p._recognize(p._gen) == ''
    p._last_loud = time.time()
    assert p._recognize(p._gen) == 'The.'


def test_short_new_word_followed_by_silence_must_survive(monkeypatch):
    p = live(monkeypatch, ['Stop.', 'Stop.', 'Go.'])
    p._utt[-SR:] = 0
    p._last_loud = time.time() - 1
    p._apply_hypothesis(p._recognize(p._gen))
    p._utt = np.concatenate((p._utt, np.full(SR//4, 2400, np.int16), np.zeros(SR, np.int16)))
    p._last_loud = time.time() - .7
    p._apply_hypothesis(p._recognize(p._gen))
    assert p._recognize(p._gen) == 'Go.'


@pytest.mark.parametrize('sentence', ['The U.S. Army arrived.', 'A U.S. Department of Energy report.',
                                      'We start at 9 a.m. Eastern time.'])
def test_abbreviations_before_proper_nouns(sentence):
    m = SentenceMachine()
    m.feed(sentence)
    assert m.feed(sentence)[0] == [sentence]


def test_hy_initializes_lazy_arrays_on_loader_thread(monkeypatch):
    import threading
    from livesub.engines import HyTranslator, Translator
    calls = []
    def load(self, path, target='Chinese'):
        self.target = target
        calls.append(('load', threading.get_ident()))
    def infer(self, text):
        calls.append(('translate', threading.get_ident()))
        return 'OK'
    monkeypatch.setattr(Translator, '__init__', load)
    monkeypatch.setattr(Translator, '__call__', infer)
    t = threading.Thread(target=HyTranslator, args=('stub', 'French'))
    t.start()
    t.join(2)
    assert calls == [('load', t.ident), ('translate', t.ident)]


def test_resume_on_first_final_event_preserves_pause(monkeypatch):
    p = live(monkeypatch, ['Hello world.', 'Hello world.'])
    p._last_loud = time.time() - 0.7
    put = p.ui_q.put

    def resume(event):
        if event[0] == 'fen':
            p._last_loud = time.time()
        put(event)

    monkeypatch.setattr(p.ui_q, 'put', resume)
    for _ in range(2):
        p._apply_hypothesis(p._recognize(p._gen))
    assert p.sent_q.qsize() == 1
    p._pauses.observe(p._last_loud)
    assert len(p._pauses.samples) == 1 and p._pauses.samples[0] >= 0.7
