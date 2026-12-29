import threading

import numpy as np

from livesub.clause import choose_break
from livesub.parakeet import Parakeet, StreamingText, unified_features
from livesub.slots import DisplaySlots
from test_pipeline import make_pipe


def test_unified_feature_layout_and_padding():
    pcm = np.random.default_rng(4).integers(-12000, 12000, 5120, dtype=np.int16)
    a = np.frombuffer(unified_features(pcm), dtype='<f4').reshape(128, 593)
    assert not a[:, 32:].any()
    assert np.abs(a[:, :32].mean(axis=1)).max() < 1e-4
    assert np.allclose(a[:, :32].std(ddof=1, axis=1), 1, atol=.001)
    assert np.isfinite(np.frombuffer(unified_features(pcm * 0), dtype='<f4')).all()


def test_unified_windowing_reset_and_streaming_history(monkeypatch):
    import livesub.parakeet as pk
    p = object.__new__(Parakeet)
    p._lock = threading.Lock()
    p.buf = np.empty(0, np.int16)
    p.unified = True
    p.vocab = {'4': '▁see'}
    p.timing = None
    windows = []
    monkeypatch.setattr(pk, 'unified_features', lambda x: windows.append(x.copy()) or b'pcm')
    monkeypatch.setattr(p, '_exchange', lambda data: b'ok' if data == b'R' else b'0 1 4')
    p.reset()
    x = np.arange(100000).astype(np.int16)
    assert p.feed(x[:5119]) == []
    assert p.feed(x[5119:7680]) == ['▁see'] * 2
    p.feed(x[7680:])
    assert len(windows) == len(x) // 2560 - 1
    for n, chunk in enumerate(windows, 2):
        end = n * 2560
        assert np.array_equal(chunk, x[max(0, end-94720):end])
    assert len(p.buf) < 94720
    p.reset()
    assert not p.feed(x[:2560])


def test_protected_title_and_decimal_and_two_sentences():
    t = StreamingText()
    done, preview = t.push(['▁Dr', '.', '▁Bell', '▁paid', '▁3', '.', '14', '.', '▁Is', '▁it', '▁right', '?'], 2, 0)
    assert done == ['Dr. Bell paid 3.14.']
    assert preview == 'Is it right?'
    assert t.push([], 2.3, 0) == (['Is it right?'], '')
    assert t.push([], 3, 1) == ([], '')


def test_clause_looks_ahead_and_preserves_all_words():
    left = 'We started the project in January and the team worked every weekend'
    assert not choose_break('She counted five thousand dollars and the bills and coins'.split())
    words = (left + ' because the deadline was Friday').split()
    assert choose_break(words) == 12
    t = StreamingText()
    done, pending = t.push(['▁' + w for w in words] + [None], 0, 0)
    assert done == [left, 'Because the deadline was Friday'] and not pending
    assert choose_break(['the'] * 24) == 24


def test_partial_translation_never_shortens_previous_or_writes_stale(monkeypatch):
    p = make_pipe(monkeypatch)
    p._fast_done[1] = ('I came', '我来了。')
    req = p._mt_committed = (p._gen, 1, p._pend_gen, p.args.to, 'I came to see you')
    write = p._preview_writer(req)
    write('我来了')
    write('我到这里来看你')
    assert p.ui_q.empty()
    write('我来了就是为了')
    assert p.ui_q.get_nowait() == ('pzh', p._pend_gen, '我来了就是为了', 1)
    late = p._preview_writer(req)
    p._gen += 1
    late('我来了就是为了见你')
    assert p.ui_q.empty()


def test_late_period_does_not_start_next_line():
    text = StreamingText()
    text.push(['▁Ready', '▁now'], 1, 0)
    assert text.push([], 2, .91) == (['Ready now'], '')
    assert text.push(['.', '▁Next', '▁topic', '.'], 2.1, 0) == ([], 'Next topic.')
    assert text.push([], 2.4, 0) == (['Next topic.'], '')


def test_movie_punctuation_alone_does_not_restart_dwell():
    slots = DisplaySlots()
    slots.feed('pen', 1, 'Here', 1)
    slots.feed('pzh', 1, 1, '这里')
    slots.advance(now=1, movie=True)
    slots.feed('fen', 1, 'Here.')
    slots.feed('fzh', 1, '', '这里。')
    slots.feed('pen', 2, 'There', 2)
    slots.feed('pzh', 2, 2, '那里')
    slots.advance(now=1.65, movie=True)
    assert slots.lines()['cz'] == '那里'


def test_prefer_comma_with_subject_to_forced_split_inside_adverb():
    words = 'We may start out a little slowly, but we expect to work harder later on'.split()
    assert choose_break(words) == 7
    t = StreamingText()
    done, _ = t.push(['▁'+w for w in words] + [None], 0, 0)
    done.extend(t.push([], 2, 2)[0])
    assert done == ['We may start out a little slowly,', 'But we expect to work harder later on']


def test_split_initialism_before_partial_name():
    t = StreamingText()
    assert not t.push(['▁The', '▁U', '.', 'S', '.'], 1, 0)[0]
    assert not t.push(['▁A', 'rmy', '▁left', '.'], 1.3, 0)[0]
    assert t.push([], 1.6, 0) == (['The U.S. Army left.'], '')


def test_oversized_packet_timeout_covers_an_unresponsive_reader():
    import os
    from types import SimpleNamespace
    import pytest
    rd, wr = os.pipe()
    with os.fdopen(rd, 'rb') as reader, os.fdopen(wr, 'wb') as writer:
        p = object.__new__(Parakeet)
        p.child = SimpleNamespace(stdin=writer, stdout=reader)
        os.set_blocking(wr, False)
        with pytest.raises(TimeoutError):
            p._exchange(b'F' * (2 ** 20), timeout=.03)


def test_late_nonmatching_preview_is_discarded(monkeypatch):
    p = make_pipe(monkeypatch)
    def complete(text):
        p._emit('We left.')
        return '我们离开了因为'
    class Model:
        __call__ = staticmethod(complete)
    p.mt = p.mt_fast = Model()
    p._run_follow((p._gen, 1, p._pend_gen, p.args.to, 'We left because'), threading.Event())
    assert p.ui_q.get_nowait()[0] == 'fen'
    assert p.ui_q.empty() and not p._fast_done


def test_next_preview_cannot_hide_an_imminent_final_word():
    slots = DisplaySlots()
    slots.feed('pen', 1, 'We can', 1)
    slots.feed('pzh', 1, 1, '我们可以')
    slots.advance(now=1., movie=True)
    slots.feed('fen', 1, 'We can go slowly.')
    slots.feed('pen', 2, 'But', 2)
    slots.feed('pzh', 2, 2, '不过')
    slots.advance(now=2., movie=True)
    assert slots.disp == 1
    slots.feed('fzh', 1, '', '我们可以慢慢走。')
    slots.advance(now=2.2, movie=True)
    assert slots.lines()['cz'] == '我们可以慢慢走。'
    slots.advance(now=2.81, movie=True)
    assert slots.lines()['cz'] == '不过'


def test_instructions_keep_conditions_unless_a_length_limit_is_reached():
    for condition in ('if', 'unless'):
        text = f'Please keep the door of the meeting room closed {condition} you need to go outside'
        stream = StreamingText()
        done, _ = stream.push(['▁'+w for w in text.split()] + ['.'], 1, 0)
        assert not done
        assert stream.push([], 1.4, 0) == ([text + '.'], '')
