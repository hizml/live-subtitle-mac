"""Capture and recognition should depend on samples, not pipe write sizes."""
import numpy as np
import pytest

from livesub import pipeline
from livesub.parakeet import Parakeet, StreamAudio
from test_pipeline import make_pipe, SR


def signal():
    # The first and third quiet blocks contain unvoiced onsets.
    rng = np.random.default_rng(7)
    return np.concatenate([rng.integers(-a, a, n, dtype=np.int16)
                           for n, a in [(SR, 70), (SR, 3200), (4 * SR, 110),
                                        (SR, 2400), (SR, 12)]])


def test_hangover_and_reentry_keep_both_soft_onsets():
    raw = signal()
    gate = StreamAudio(.008, 2)
    got = gate.feed(raw)
    assert gate.quiet == SR
    assert np.array_equal(got, np.concatenate((raw[SR-2560:4*SR], raw[6*SR-2560:])))


@pytest.mark.parametrize('size', [1, 119, 320, 533, 5133, 16000, 32811])
def test_arbitrary_chunking_produces_same_audio(size):
    raw = signal()
    gate = StreamAudio(.008, 2)
    actual = np.concatenate([gate.feed(raw[i:i+size]) for i in range(0, len(raw), size)])
    expected = StreamAudio(.008, 2).feed(raw)
    assert np.array_equal(actual, expected)
    assert gate.quiet == SR


def test_abrupt_loud_start_does_not_need_preroll():
    gate = StreamAudio(.008, 2)
    pcm = np.full(320, 650, np.int16)
    assert not len(gate.feed(pcm[:319]))
    assert np.array_equal(gate.feed(pcm[-1:]), pcm)
    assert gate.quiet == 0


def test_odd_pipe_read_keeps_half_a_sample(monkeypatch):
    p = make_pipe(monkeypatch)
    p.asr = object.__new__(Parakeet)
    p.running = True
    raw = signal().tobytes()
    packets = iter([raw[:1], raw[1:875], raw[875:9012], raw[9012:]])
    def read(*args):
        b = next(packets, b'')
        if not b:
            p.running = False
        return b
    with monkeypatch.context() as patch:
        patch.setattr(pipeline._select, 'select', lambda *a: ([54321], [], []))
        patch.setattr(pipeline.os, 'read', read)
        patch.setattr(pipeline.os, 'close', lambda fd: None)
        p._read_loop(p._gen, 54321)
    expected = StreamAudio(p.T.rms_loud, p.T.loud_gate_sec).feed(signal())
    assert np.array_equal(p._utt, expected)
    assert p._since_asr == len(expected)
    assert p._stream_quiet == 1


def test_quiet_tick_can_finish_opener_without_more_audio(monkeypatch):
    p = make_pipe(monkeypatch)
    p.asr = object.__new__(Parakeet)
    p.running = True
    p._last_loud = 1
    p._stream_quiet = 3.
    p._english.push(['▁During', '▁lunch'], 1, 0)
    p._stream_tick(p._gen, p.asr)
    assert p.sent_q.get_nowait()[0] == 'During lunch'
