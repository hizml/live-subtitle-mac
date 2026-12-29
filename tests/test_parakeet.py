import threading
import time
import numpy as np
from livesub.parakeet import features, StreamingText, Parakeet
from test_pipeline import make_pipe


def test_native_packet_is_128_by_17():
    for pcm in (np.zeros(2560, np.int16), np.arange(2560, dtype=np.int16)):
        x = np.frombuffer(features(pcm), dtype='<f4')
        assert len(x) == 128 * 17 and np.isfinite(x).all()


def test_split_audio_and_encoder_reset_keep_overlap(monkeypatch):
    p = object.__new__(Parakeet)
    p._lock = threading.Lock()
    p.buf = np.empty(0, np.int16)
    p.timing = None
    p.vocab = {'5':'▁the'}
    messages = []
    def exchange(data):
        messages.append(data)
        return b'1 2 5 1024' if data.startswith(b'F') else b'ok'
    monkeypatch.setattr(p, '_exchange', exchange)
    pcm = np.arange(4000, dtype=np.int16)
    assert not p.feed(pcm[:2559])
    assert p.feed(pcm[2559:]) == ['▁the', None, '▁the', None]
    assert messages == [b'F'+features(pcm[:2560]), b'R', b'F'+features(pcm[1280:3840]), b'R']
    assert np.array_equal(p.buf, pcm[2560:])
    p.reset()
    assert not len(p.buf)


def test_partial_subword_must_wait_for_complete_word():
    text = StreamingText()
    assert text.push(['▁I','▁need','▁he'], 10, 0) == ([], 'I need')
    assert text.push(['lp'], 10.1, 0) == ([], 'I need')
    assert text.push([], 10.4, 0) == ([], 'I need help')
    assert text.push([None], 10.5, .5) == (['I need help'], '')
    assert text.push([], 12, 2) == ([], '')


def test_keep_words_across_incomplete_endpoint_and_multiple_sentences():
    text = StreamingText()
    text.push(['▁on','▁the',None], 1, 0)
    done, pending = text.push(['▁street',None,'▁yes',None], 1.2, 0)
    assert done == ['On the street', 'Yes'] and not pending
    text.push(['▁yes'], 2, 0)
    assert text.push([], 3.1, 1) == (['Yes'], '')


def test_stream_asr_while_gpu_is_busy_and_stale_callback_ignored(monkeypatch):
    pipe = make_pipe(monkeypatch)
    pipe.running = True
    engine = pipe.asr = object.__new__(Parakeet)
    pipe._last_loud = time.time()
    pipe._utt = np.arange(3100, dtype=np.int16)
    pipe._since_asr = 3100
    received = []
    def feed(pcm):
        received.append(len(pcm))
        return ['▁good','▁day',None]
    monkeypatch.setattr(engine,'feed',feed)
    with pipe._gpu_lock:
        t = threading.Thread(target=pipe._stream_tick, args=(pipe._gen,engine), daemon=True)
        t.start()
        t.join(1)
        assert not t.is_alive()
    pipe._stream_tick(pipe._gen, engine)
    assert received == [3100]
    assert pipe.sent_q.get_nowait()[0] == 'Good day'
    def stop(pcm):
        pipe._gen += 1
        return ['▁late', None]
    monkeypatch.setattr(engine,'feed',stop)
    pipe._utt = np.ones(1600, np.int16)
    pipe._since_asr = 1600
    pipe._stream_tick(pipe._gen, engine)
    assert pipe.sent_q.empty()


def test_launch_after_child_failure_can_be_retried(monkeypatch):
    from livesub.models import ANE_ASR
    pipe = make_pipe(monkeypatch)
    pipe.args.asr = ANE_ASR
    engine = pipe.asr = object.__new__(Parakeet)
    closed = []

    def disconnected():
        raise BrokenPipeError()

    monkeypatch.setattr(engine, 'reset', disconnected)
    monkeypatch.setattr(engine, 'close', lambda: closed.append(True))
    pipe._start_sync(None)
    assert pipe.asr is None and not pipe.running and not pipe.loading
    assert closed and '重新开始' in pipe.last_error


def test_stream_words_are_not_lost_at_forced_boundary():
    stream = StreamingText()
    words = ['work'] * 16 + ['and', 'play'] + ['yes']*28
    done, pending = stream.push(['▁'+w for w in words] + [None], 7, 0)
    assert len(done) == 3 and not pending
    assert ' '.join(done).lower().split() == words
