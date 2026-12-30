"""Regression cases for verified decoding and local revisions in long captions."""
import pytest
from livesub.engines import _verified_tokens
from livesub.parakeet import StreamingText
from livesub.pipeline import _PreviewOnly
from livesub.slots import DisplaySlots
from test_stable_preview import build

@pytest.mark.parametrize('predictions,kept,seed', [
    ([5, 8, 6, 99], [], 5),
    ([2, 5, 6, 99], [2], 5),
    ([2, 8, 5, 99], [2, 8], 5),
    ([2, 8, 6, 99], [2, 8, 6], 99),
])
def test_verified_prefix_stops_at_first_mismatch(predictions, kept, seed):
    guesses = [2, 8, 6]
    accepted, following = _verified_tokens(guesses, predictions)
    assert (accepted, following) == (kept, seed)
    accepted.append(following)
    assert guesses == [2, 8, 6]

@pytest.mark.parametrize('suffix', ['', '.'])
def test_verified_preview_cannot_set_final_wording(monkeypatch, suffix):
    p = build(monkeypatch)
    src = 'The team reviewed our revised proposal'
    provisional = _PreviewOnly((src, '团队批准了我们修改后的提议'))
    assert p._reuse_translation(provisional, src + suffix) is None
    assert p._reuse_translation((src, '团队审查了我们修改后的提议'), src + suffix)

@pytest.mark.parametrize('bad', ['他们审查了我们……', '他们审查了……的提议', '他们审查了我们...', '他们审查了我们�'])
def test_broken_preview_neither_anchors_nor_becomes_final(monkeypatch, bad):
    p = build(monkeypatch)
    src = 'The team reviewed the proposal'
    assert p._reuse_translation((src, bad), src) is None
    assert p._preferred_prefix((src, bad), src + ' again') is None

def test_early_word_only_affects_preview_and_allows_continuation():
    t = StreamingText()
    assert t.push(['▁We', '▁can', '▁work'], 1., 0.)[1] == 'We can'
    assert t.push([], 1.09, 0.) == ([], 'We can work')
    assert t.push(['shop'], 1.16, 0.) == ([], 'We can')
    assert t.push(['▁this', '.'], 1.32, 0.)[1] == 'We can workshop this.'
    assert t.push([], 1.62, .3) == (['We can workshop this.'], '')

def test_incomplete_suffix_still_waits():
    t = StreamingText()
    t.push(['▁It', '▁is', '▁pos', 'sib'], 1., 0.)
    assert t.push([], 1.09, 0.) == ([], 'It is')
    assert t.push(['le', '.'], 1.16, 0.) == ([], '')  # short restart guard
    assert t.push([], 1.46, 0.) == (['It is possible.'], '')

EN = 'The team confirmed our proposal for the weekly meeting'
ZH = '小组确认了我们的例会提案'

def display():
    s = DisplaySlots()
    s.feed('pen', 1, EN, 1)
    s.feed('pzh', 1, 1, ZH)
    s.advance(now=1., movie=True)
    return s

def step(s, when, text=None, final=False):
    if text:
        s.feed('fzh' if final else 'pzh', 1, 1, text)
    s.advance(now=when, movie=True)
    return s.lines()['cz']

def test_transient_middle_revision_recovers_without_flashing():
    s = display()
    s.feed('pen', 1, EN + ' tomorrow', 1)
    assert step(s, 1.52, '团队核实了我们的例会提议') == ZH
    assert step(s, 1.6, ZH + '和时间') == ZH + '和时间'

def test_final_bypasses_pending_middle_rewrite():
    s = display()
    assert step(s, 1.5, '团队核实了我们的例会提议') == ZH
    s.feed('fen', 1, EN + '.')
    assert step(s, 1.51, '例会提案已确认。', True) == '例会提案已确认。'
    assert step(s, 2.) == '例会提案已确认。'

def test_persistent_revision_is_not_starved():
    s = display()
    assert step(s, 1.5, '团队核实了我们的例会提议') == ZH
    assert step(s, 1.8, '小组核实了我们的例会提案') == ZH
    assert step(s, 1.91) == '小组核实了我们的例会提案'

@pytest.mark.parametrize('update', ['团队没有确认我们的提案', '团队确认了我们的2项提案'])
def test_change_of_meaning_bypasses_new_hold(update):
    assert step(display(), 1.27, update) == update


def test_real_revision_cancels_an_active_stream_before_it_finishes(monkeypatch):
    import threading
    from livesub.engines import HyTranslator
    from livesub.parakeet import Parakeet
    from test_pipeline import wait_until

    p = build(monkeypatch)
    p.asr = object.__new__(Parakeet)
    seen, resume, stale_tail = threading.Event(), threading.Event(), threading.Event()

    class FakeHy(HyTranslator):
        def __init__(self):
            self.target = 'Chinese'

        def __call__(self, text, *, on_prefix=None, **kwargs):
            if 'cannot' in text:
                return '他们不能按时完成'
            on_prefix('他们能够')
            seen.set()
            assert resume.wait(2)
            on_prefix('他们能够按时完成')
            stale_tail.set()
            return '他们能够按时完成。'

    p.mt_fast = p.mt = FakeHy()
    p._follow('They can finish the job on time')
    assert seen.wait(2)
    p._follow('They cannot finish the job on time')
    resume.set()
    assert wait_until(lambda: p._inflight is None)
    assert not stale_tail.is_set()
    assert p._fast_done[1][1] == '他们不能按时完成'
    assert [m[2] for m in p.ui_q.queue] == ['他们能够', '他们不能按时完成']


def test_provisional_late_period_confirms_all_words_without_added_punctuation(monkeypatch):
    import threading
    p = build(monkeypatch)
    text = 'That is the plan we agreed on'
    p._fast_done[1] = _PreviewOnly((text, '不完整的译文'))
    threading.Thread(target=p._mt_worker, daemon=True).start()
    p._emit(text + '.')
    assert p.ui_q.get(timeout=2)[0] == 'fen'
    assert p.ui_q.get(timeout=2)[2] == '完整的译文。'
    assert p.mt.calls == [text]


def test_final_question_never_uses_plain_declarative(monkeypatch):
    import threading
    p = build(monkeypatch)
    text = 'That is the plan we agreed on'
    p._fast_done[1] = _PreviewOnly((text, '旧译文'))
    threading.Thread(target=p._mt_worker, daemon=True).start()
    p._emit(text + '?')
    assert p.ui_q.get(timeout=2)[0] == 'fen'
    assert p.ui_q.get(timeout=2)[0] == 'fzh'
    assert p.mt.calls == [text + '?']


def test_movie_combines_interior_rewrites_with_an_unchanged_number():
    s = display()
    assert step(s, 1.3, '小组确认了我们的2项例会提案') == '小组确认了我们的2项例会提案'
    s.feed('pen', 1, EN + ' as expected', 1)
    assert step(s, 1.6, '团队已核实了例会提出的2项提案和方案') == '小组确认了我们的2项例会提案'
    extension = '小组确认了我们的2项例会提案和方案'
    assert step(s, 1.7, extension) == extension
    assert step(s, 2.1) == extension


@pytest.mark.parametrize('edit', ['团队核实了我们的13项提案', '团队核实了我们的2项提案'])
def test_movie_quantity_correction_is_not_a_cosmetic_rewrite(edit):
    s = display()
    step(s, 1.3, '小组确认了我们的3项例会提案')
    assert step(s, 1.6, edit) == edit


def test_repeated_interior_changes_cannot_postpone_display_indefinitely():
    s = display()
    for i in range(1, 6):
        assert step(s, 1 + i / 10, '团队核实了我们例会的提案和方案') == ZH
    assert step(s, 1.59) == '团队核实了我们例会的提案和方案'


def test_new_context_can_correct_a_clause_before_the_tail_is_complete():
    s = display()
    revised = '团队核实了我们的例会提议，也讨论了接下来……'
    assert step(s, 1.3, revised) == revised
