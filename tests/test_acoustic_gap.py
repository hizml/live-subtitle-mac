"""Unified predictor recovery at an acoustic gap, using the real packet boundaries."""

import threading

import numpy as np
import pytest

from livesub.parakeet import Parakeet


HOP = 2560


def engine(monkeypatch, tokens, *, unified=True, fail_reset=False):
    import livesub.parakeet as pk
    p = object.__new__(Parakeet)
    p.unified = unified
    p._lock = threading.Lock()
    p.timing = None
    p.vocab = {'1': '▁start', '2': '▁again'}
    events = []
    monkeypatch.setattr(pk, 'unified_features', lambda pcm: pcm.tobytes())
    monkeypatch.setattr(pk, 'features', lambda pcm: pcm.tobytes())
    count = 0

    def exchange(request):
        nonlocal count
        if request == b'R':
            events.append('reset')
            return b'fail' if count and fail_reset else b'ok'
        assert request[:1] == b'F'
        events.append(np.frombuffer(request[1:], dtype=np.int16).copy())
        count += 1
        return b'0 1 ' + tokens.get(count, b'')

    p._exchange = exchange
    p.reset()
    events.clear()
    return p, events


@pytest.mark.parametrize('chunk', [713, HOP, 1000000])
def test_gap_keeps_undecoded_hop_exactly_once(monkeypatch, chunk):
    p, events = engine(monkeypatch, {1: b'1', 20: b'2'})
    pcm = np.random.default_rng(6).integers(-150, 150, size=22*HOP+41, dtype=np.int16)
    out = []
    for i in range(0, len(pcm), chunk):
        out.extend(p.feed(pcm[i:i+chunk]))
    assert out == ['▁start', '▁again']
    assert [i for i,x in enumerate(events) if isinstance(x,str)] == [19]
    assert np.array_equal(events[20], pcm[19*HOP:21*HOP])
    assert np.array_equal(events[21], pcm[19*HOP:22*HOP])
    assert np.array_equal(p.buf[p._history:], pcm[22*HOP:])


@pytest.mark.parametrize('tokens,amplitude,unified', [
    ({}, 0, True),                       # silence before any speech
    ({1:b'1'}, 2500, True),               # continuous audible activity
    ({1:b'1', 18:b'2'}, 0, True),         # a short break
    ({1:b'1'}, 0, False),                 # separate EOU model
])
def test_no_reset_when_evidence_is_incomplete(monkeypatch, tokens, amplitude, unified):
    p, events = engine(monkeypatch, tokens, unified=unified)
    p.feed(np.full(29*HOP, amplitude, np.int16))
    assert all(isinstance(x,np.ndarray) for x in events)


def test_background_quieting_late_resets_only_once(monkeypatch):
    p, events = engine(monkeypatch, {1:b'1'})
    p.feed(np.full(25*HOP, 800, np.int16))
    p.feed(np.zeros(55*HOP, np.int16))
    assert [i for i,x in enumerate(events) if isinstance(x,str)] == [27]


def test_explicit_session_reset_disarms_recovery(monkeypatch):
    p, events = engine(monkeypatch, {1:b'1'})
    p.feed(np.zeros(15*HOP, np.int16))
    p.reset()
    events.clear()
    p.feed(np.zeros(25*HOP, np.int16))
    assert all(isinstance(x,np.ndarray) for x in events)


def test_predictor_reset_failure_is_reported(monkeypatch):
    p, _ = engine(monkeypatch, {1:b'1'}, fail_reset=True)
    with pytest.raises(RuntimeError, match='Core ML'):
        p.feed(np.zeros(20*HOP, np.int16))
