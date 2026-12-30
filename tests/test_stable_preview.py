"""Late punctuation, revised ASR hypotheses and movie presentation."""
import threading

import pytest

from livesub.engines import HyTranslator
from livesub.slots import DisplaySlots
from test_pipeline import make_pipe, wait_until


class LocalHy(HyTranslator):
    def __init__(self):
        self.target = 'Chinese'
        self.calls = []

    def __call__(self, source, **opts):
        self.calls.append(source)
        return '新译文。' if source.endswith('.') else '完整的译文'


def build(monkeypatch):
    p = make_pipe(monkeypatch)
    p.mt = p.mt_fast = LocalHy()
    return p


@pytest.mark.parametrize('ending', ['', '。'])
def test_late_period_reuses_complete_translation(monkeypatch, ending):
    p = build(monkeypatch)
    text = 'She wrote a senior thesis'
    p._fast_done[1] = text, '她写了一篇毕业论文' + ending
    threading.Thread(target=p._mt_worker, daemon=True).start()
    p._emit(text + '.')
    assert p.ui_q.get(timeout=2)[0] == 'fen'
    assert p.ui_q.get(timeout=2)[2] == '她写了一篇毕业论文。'
    assert not p.mt.calls


@pytest.mark.parametrize('old,final,zh', [
    ('We left', 'We left?', '我们走了'),
    ('We left', 'We left!', '我们走了'),
    ('We do', 'We do not.', '我们会的'),
    ('We paid 15 dollars', 'We paid 50 dollars.', '付了十五元'),
    ('We paid 15', 'We paid 15.', '付了十五元'),
    ('We met Dr', 'We met Dr.', '我们遇见了医生'),
    ('We met Mrs', 'We met Mrs.', '我们遇见了女士'),
    ('It is in the U.S', 'It is in the U.S.', '在美国'),
    ('We left', 'We left.', '我们……'),
    ('We left', 'We left.', '我们...'),
    ('We left', 'We left.', '我们，'),
    ('We left', 'We left.', 'Why?'),
])
def test_incomplete_or_changed_translation_is_not_reused(monkeypatch, old, final, zh):
    assert build(monkeypatch)._reuse_translation((old, zh), final) is None


def test_rewrite_during_inference_does_not_flash_obsolete_number(monkeypatch):
    p = build(monkeypatch)
    start, release = threading.Event(), threading.Event()
    def mt(text):
        if 'fifteen' in text:
            start.set()
            assert release.wait(2)
            return '十五美元'
        return '五十美元'
    p.mt = p.mt_fast = mt
    p._follow('We paid fifteen dollars')
    assert start.wait(2)
    p._follow('We paid fifty dollars')
    release.set()
    assert wait_until(lambda: p._inflight is None)
    assert [x[2] for x in p.ui_q.queue] == ['五十美元']
    p._drop_pending_slot()
    assert not p._fast_done


def test_inflight_period_waits_for_same_model_result(monkeypatch):
    p = build(monkeypatch)
    started, release = threading.Event(), threading.Event()

    class Slow(LocalHy):
        def __call__(self, source, **opts):
            started.set()
            assert release.wait(2)
            return super().__call__(source, **opts)

    p.mt = p.mt_fast = Slow()
    threading.Thread(target=p._mt_worker, daemon=True).start()
    p._follow('She wrote a book')
    assert started.wait(2)
    p._emit('She wrote a book.')
    p._pend_gen += 1
    release.set()
    assert wait_until(lambda: any(x[0] == 'fzh' for x in p.ui_q.queue))
    assert p.mt.calls == ['She wrote a book']
    assert list(p.ui_q.queue)[-1][2] == '完整的译文。'


def test_coalesce_competing_drafts_but_release_without_more_messages():
    slots = DisplaySlots()
    slots.feed('pen', 1, 'We', 1)
    def show(t, zh=None):
        if zh:
            slots.feed('pzh', 1, 1, zh)
        slots.advance(now=t, movie=True)
        return slots.lines()['cz']
    assert show(1, '我们') == '我们'
    assert show(1.02, '我们会去') == '我们会去'
    assert show(1.11, '咱们可能') == '我们会去'
    assert show(1.19, '或许我们会去') == '我们会去'
    assert show(1.25) == '或许我们会去'
    assert show(1.30, '也许') == '或许我们会去'
    slots.feed('fen', 1, 'We will go.')
    slots.feed('fzh', 1, '', '我们会去。')
    assert show(1.31) == show(1.70) == '我们会去。'


def test_movie_waits_for_next_chinese_even_when_english_is_ready():
    s = DisplaySlots()
    s.feed('pen', 1, 'We', 1)
    s.feed('pzh', 1, 1, '我们')
    s.advance(now=1, movie=True)
    s.feed('fen', 1, 'We left.')
    s.feed('pen', 2, 'Next', 2)
    s.advance(now=6, movie=True)
    assert s.disp == 1
    s.feed('fzh', 1, '', '我们走了。')
    s.feed('pzh', 2, 2, '接下来')
    s.advance(now=6.1, movie=True)
    assert s.lines()['cz'] == '我们走了。'
    s.advance(now=6.8, movie=True)
    assert s.disp == 2


def test_movie_missing_middle_translation_cannot_block_queue():
    s = DisplaySlots()
    for i in range(1, 5):
        s.feed('fen', i, f'Line {i}.')
        if i not in (2, 3):
            s.feed('fzh', i, '', f'第{i}句。')
    for t in (1, 1.61, 2.22, 2.83, 3.44, 4.05, 4.66):
        s.advance(now=t, movie=True)
    assert s.lines()['cz'] == "第4句。"


def test_switch_to_study_releases_pending_movie_rewrite():
    s = DisplaySlots()
    s.feed('pen', 1, 'We', 1)
    s.feed('pzh', 1, 1, '我们')
    s.advance(now=1, movie=True)
    s.feed('pzh', 1, 1, '咱们去')
    s.advance(now=1.12, movie=True)
    assert s.lines()['cz'] == '我们'
    s.advance(now=1.13, movie=False)
    assert s.lines()['cz'] == '咱们去'


@pytest.mark.parametrize('same_tick', [True, False])
def test_pending_rewrite_is_not_released_after_sentence_shortens(same_tick):
    s = DisplaySlots()
    s.feed('pen', 1, 'We left', 1)
    s.feed('pzh', 1, 1, '我们走了')
    s.advance(now=1, movie=True)
    s.feed('pen', 1, 'We left because', 1)
    s.feed('pzh', 1, 1, '由于某种原因我们走了')
    if not same_tick:
        s.advance(now=1.1, movie=True)
    s.feed('fen', 1, 'We left.')
    s.advance(now=1.25, movie=True)
    assert s.lines()['cz'] == '我们走了'


@pytest.mark.parametrize('pending, should_clear', [
    ('She works here, and she', False),
    ('She works here and she', False),
    ('She works elsewhere and she', True),
])
def test_no_previous_caption_flash_on_clause_split(monkeypatch, pending, should_clear):
    import numpy as np
    from livesub.parakeet import Parakeet
    p = build(monkeypatch)
    engine = p.asr = object.__new__(Parakeet)
    engine.feed = lambda pcm: []
    p._english.push = lambda *a: (['She works here,'], '')
    p._pend_show = pending
    p._utt = np.ones(320, dtype=np.int16)
    p._since_asr = 320
    p.running = True
    p._last_loud = 1
    p._stream_tick(p._gen, engine)
    assert [x[0] for x in p.ui_q.queue] == (['pclear','fen'] if should_clear else ['fen'])
