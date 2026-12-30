from livesub.slots import DisplaySlots
from test_pipeline import make_pipe, wait_until


def test_target_switch_reissues_preview_even_without_new_words(monkeypatch):
    class Model:
        def __call__(self, text):
            return self.target + text

    p = make_pipe(monkeypatch)
    p.running = True
    p.mt = p.mt_fast = Model()
    s = DisplaySlots()
    def drain():
        while not p.ui_q.empty():
            kind, o, t, seq = p.ui_q.get_nowait()
            s.feed(kind, seq, o, t)
    p._pend_show = 'We finally arrived'
    p.ui_q.put(('pen', p._pend_show, p._pend_gen, 1))
    p._follow(p._pend_show)
    assert wait_until(lambda: p._inflight is None)
    drain()
    assert s.lines()['cz'].startswith('Chinese')
    p.change_target('Japanese')
    assert wait_until(lambda: p._inflight is None)
    drain()
    assert s.lines()['cz'] == 'JapaneseWe finally arrived'
    assert p._sseq == 0


def test_target_switch_never_reopens_a_committed_preview(monkeypatch):
    p = make_pipe(monkeypatch)
    p.running = True
    p.mt = p.mt_fast = lambda text: '译文'
    p._follow('We left')
    assert wait_until(lambda: p._inflight is None)
    p._emit('We left.')
    p.change_target('Japanese')
    assert p._preview_source is None
    assert p._sseq == 1
    assert all(item[3] == 1 for item in p.ui_q.queue)
    assert list(p.sent_q.queue)[-1] == ('We left.', 1, p._gen, 'Japanese')
