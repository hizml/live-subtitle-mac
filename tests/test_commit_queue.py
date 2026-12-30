"""定稿队列并发回归（0.11.5）：_mt_worker / _run_follow / _reuse_translation。

无模型：Hy-MT3 用 FakeHy 替身，跑真实线程与真实锁；gate 不开就停在"推理中"（占着 GPU 锁），
用来卡住时序。覆盖：在途相同句、末尾标点、纠错/否定/数字、换语言/换会话、过期任务、
_PreviewOnly 不得冒充定稿、重复推理。
"""
import threading
import time
from types import SimpleNamespace

import pytest

from livesub.engines import HyTranslator
from livesub.parakeet import Parakeet
from livesub.pipeline import _PreviewOnly
from test_pipeline import make_pipe, wait_until

A = 'She wrote a book'


class FakeHy(HyTranslator):
    """Hy-MT3 替身：每次推理记 (源文, 选项)；gate 未开则停在推理中（持有 GPU 锁）"""
    def __init__(self, zh='完整的译文'):
        self.target, self.calls, self.zh = 'Chinese', [], zh
        self.gate = threading.Event()
        self.entered = threading.Event()
        self.model = SimpleNamespace(model_type='hunyuan_v1_dense')

    def __call__(self, source, **opts):
        self.calls.append((source, tuple(sorted(opts))))
        self.entered.set()
        self.gate.wait(3)
        return self.zh(source, opts) if callable(self.zh) else self.zh


def build(monkeypatch, zh='完整的译文', hold=False):
    p = make_pipe(monkeypatch)
    mt = FakeHy(zh)
    if not hold:
        mt.gate.set()
    p.mt = p.mt_fast = mt
    p.asr = object.__new__(Parakeet)        # 流式识别形态：走 draft/prefer 跟译分支
    threading.Thread(target=p._mt_worker, daemon=True).start()
    return p, mt


def sources(mt):
    return [c[0] for c in mt.calls]


def finals(p):
    return [m[2] for m in p.ui_q.queue if m[0] == 'fzh']


# ─── 在途相同句：等结果复用，不重复推理 ───

@pytest.mark.parametrize('final, zh', [(A, '她写了一本书'), (A + '.', '她写了一本书。')])
def test_inflight_identical_sentence_is_waited_for_and_reused(monkeypatch, final, zh):
    p, mt = build(monkeypatch, zh='她写了一本书', hold=True)
    p._follow(A)
    assert mt.entered.wait(2)                 # 跟译正占 GPU
    p._emit(final)                            # 定稿到了：原文相同，只差末尾句号
    mt.gate.set()
    assert wait_until(lambda: finals(p))
    assert sources(mt) == [A]
    assert finals(p) == [zh]


def test_inflight_follow_queued_behind_gpu_is_still_waited_for(monkeypatch):
    p, mt = build(monkeypatch, zh='她写了一本书')
    p._gpu_lock.acquire()                     # 识别正占 GPU：跟译已派出但还没解码
    p._follow(A)
    assert wait_until(lambda: p._stream_waiting == 1)
    p._emit(A + '.')
    p._gpu_lock.release()
    assert wait_until(lambda: finals(p))
    assert sources(mt) == [A]
    assert finals(p) == ['她写了一本书。']


def test_cosmetic_refollows_never_spawn_a_second_inference(monkeypatch):
    p, mt = build(monkeypatch, zh='她写了一本书', hold=True)
    p._follow(A)
    assert mt.entered.wait(2)
    for text in (A, A + ',', A + '.'):        # 识别只改了末尾标点
        p._follow(text)
    assert p._latest is None                  # 合并掉，不排第二个任务
    mt.gate.set()
    assert wait_until(lambda: p._inflight is None)
    assert sources(mt) == [A]
    p._emit(A + '.')
    assert wait_until(lambda: finals(p))
    assert sources(mt) == [A]
    assert finals(p) == ['她写了一本书。']


# ─── 纠错 / 否定 / 数字 / 非句号末尾标点：在途旧译不复用、不上屏 ───

@pytest.mark.parametrize('preview, final', [
    ('They can finish the job', 'They cannot finish the job.'),   # 否定
    ('We paid fifteen dollars', 'We paid fifty dollars.'),        # 数字
    ('We left', 'We left?'),                                      # 疑问
    ('We left', 'We left!'),                                      # 感叹
    ('We left', 'We left,'),                                      # 逗号不算句号
    ('She wrote a book and', 'She wrote a book.'),                # 定稿比在途短
])
def test_inflight_revision_gets_fresh_final_and_stale_is_dropped(monkeypatch, preview, final):
    p, mt = build(monkeypatch, zh=lambda s, o: '旧译' if s == preview else '新译', hold=True)
    p._follow(preview)
    assert mt.entered.wait(2)
    done = p._inflight[1]
    p._emit(final)
    mt.gate.set()
    done.wait(2)
    assert not p._fast_done                  # 旧译不入缓存
    assert not any(m[0] == 'pzh' for m in p.ui_q.queue)
    assert wait_until(lambda: finals(p))
    assert sources(mt) == [preview, final]
    assert finals(p) == ['新译']


# ─── 过期任务：待发槽作废 / 换会话 / 换语言 / 旧队列项 ───

def test_dropped_pending_slot_discards_inflight_translation(monkeypatch):
    p, mt = build(monkeypatch, zh='过期译文', hold=True)
    p._follow(A)
    assert mt.entered.wait(2)
    done = p._inflight[1]
    p._drop_pending_slot()                   # ASR 整体撤回残句：代号 +1
    mt.gate.set()
    done.wait(2)
    assert not p._fast_done
    assert not any(m[0] == 'pzh' for m in p.ui_q.queue)
    assert p._inflight is None


def test_session_restart_while_final_waits_drops_stale_everything(monkeypatch):
    p, mt = build(monkeypatch, zh=lambda s, o: f'[{s}]', hold=True)
    p._follow(A)
    assert mt.entered.wait(2)
    done = p._inflight[1]
    p._emit(A + '.')                         # 精修正等在途跟译
    p._reset_session_state()                 # 用户停止再开始：世代 +1、队列清空
    p.sent_q.put(('Probe.', 7, p._gen, 'Chinese'))   # 新世代探针：确认精修线程已越过旧任务
    mt.gate.set()
    done.wait(2)
    assert wait_until(lambda: finals(p))
    assert [(m[3], m[2]) for m in p.ui_q.queue if m[0] == 'fzh'] == [(7, '[Probe.]')]
    assert not p._fast_done
    assert not any(m[0] == 'pzh' for m in p.ui_q.queue)


def test_language_switch_while_final_waits_never_emits_old_language(monkeypatch):
    p, mt = build(monkeypatch, zh=lambda s, o: f'[{mt.target}]', hold=True)
    p._follow(A)
    assert mt.entered.wait(2)
    done = p._inflight[1]
    p._emit(A + '.')
    p.change_target('Japanese')              # 旧语言的在途结果不得覆盖新语言
    mt.gate.set()
    done.wait(2)
    assert not p._fast_done
    assert wait_until(lambda: finals(p))
    assert finals(p) == ['[Japanese]']
    assert not any(m[2] == '[Chinese]' for m in p.ui_q.queue)


def test_stale_queue_items_are_skipped_without_inference(monkeypatch):
    p, mt = build(monkeypatch)
    p.sent_q.put(('Old gen.', 1, p._gen - 1, 'Chinese'))
    p.sent_q.put(('Old lang.', 1, p._gen, 'French'))
    p.sent_q.put((A + '.', 2, p._gen, 'Chinese'))
    assert wait_until(lambda: finals(p))
    assert [(m[3], m[2]) for m in p.ui_q.queue if m[0] == 'fzh'] == [(2, '完整的译文')]
    assert sources(mt) == [A + '.']


# ─── _PreviewOnly 不得冒充定稿 ───

@pytest.mark.parametrize('final', [A, A + '.'])
def test_preview_only_is_redecoded_even_when_source_matches(monkeypatch, final):
    p, mt = build(monkeypatch, zh='干净的定稿')
    p._fast_done[1] = _PreviewOnly((A, '带草稿偏差的译文'))
    p._emit(final)
    assert wait_until(lambda: finals(p))
    assert finals(p) == ['干净的定稿。' if final.endswith('.') else '干净的定稿']
    assert sources(mt) == ([A] if final.endswith('.') else [final])


def test_accelerated_preview_is_marked_provisional_and_final_is_clean(monkeypatch):
    def zh(source, opts):
        return '带偏差的译文' if 'draft' in opts else '干净的译文'
    p, mt = build(monkeypatch, zh=zh)
    p._fast_done[1] = ('She wrote a', '她写下了一本很厚的书')   # 上一拍干净跟译，够格当草稿
    p._follow(A)
    assert wait_until(lambda: p._inflight is None)
    assert isinstance(p._fast_done[1], _PreviewOnly)
    assert p._fast_done[1][1] == '带偏差的译文'
    p._emit(A + '.')
    assert wait_until(lambda: finals(p))
    assert finals(p) == ['干净的译文。']      # 定稿来自无草稿的串行解码
    assert sources(mt) == [A, A]
    assert ['draft' in c[1] for c in mt.calls] == [True, False]


def test_two_layer_setup_never_reuses_fast_layer_as_final(monkeypatch):
    p = make_pipe(monkeypatch)
    p.mt, p.mt_fast = FakeHy('精修'), FakeHy('快层')
    p.mt.gate.set()
    p.mt_fast.gate.set()
    threading.Thread(target=p._mt_worker, daemon=True).start()
    p._fast_done[1] = (A, '快层')
    assert p._reuse_translation(p._fast_done[1], A) is None
    p._emit(A + '.')
    assert wait_until(lambda: finals(p))
    assert finals(p) == ['精修']
    assert sources(p.mt) == [A + '.'] and not p.mt_fast.calls


def _biased(source, opts):
    if 'draft' in opts:
        return '带偏差的译文'
    return '我们……' if not source.endswith('.') else '干净的定稿'


def test_preview_only_prefix_must_not_seed_a_confirmed_translation(monkeypatch):
    p, mt = build(monkeypatch, zh=lambda s, o: (
        '他们按时完成了' if s == 'They can finish the job' else '他们按时完成了工作'))
    p._fast_done[1] = ('They can finish', '他们按时完成了任务')
    p._follow('They can finish the job')
    assert wait_until(lambda: p._inflight is None)
    assert isinstance(p._fast_done[1], _PreviewOnly)
    p._preview_at = time.monotonic() - 1      # 跳过"长一两个词先等等"的合并
    p._follow('They can finish the job on time')
    assert wait_until(lambda: p._inflight is None)
    assert [tuple(k for k in c[1] if k != 'on_prefix') for c in mt.calls] == [('draft',), ('prefer',)]
    assert isinstance(p._fast_done[1], _PreviewOnly)


def idle_case(monkeypatch, output, *, hold=False):
    p, mt = build(monkeypatch, zh=output, hold=hold)
    req = (p._gen, 1, p._pend_gen, 'Chinese', A)
    p._mt_committed = p._preview_source = req
    hit = _PreviewOnly((A, '过早的推断'))
    p._fast_done[1] = hit
    p._preview_at = time.monotonic() - .5
    p._follow(A)
    assert mt.entered.wait(2)
    return p, mt, hit


def test_idle_confirmation_is_silent_and_used_once(monkeypatch):
    p, mt, hit = idle_case(monkeypatch, '她写了一本书')
    assert wait_until(lambda: hit.confirmed)
    for _ in range(4):
        p._follow(A)
    assert p.ui_q.empty()
    p._emit(A + '.')
    assert wait_until(lambda: finals(p))
    assert finals(p) == ['她写了一本书。']
    assert mt.calls == [(A, ('on_prefix',))]


def test_rejected_idle_confirmation_not_repeated_on_period(monkeypatch):
    p, mt, hit = idle_case(monkeypatch, _biased)
    assert wait_until(lambda: hit.rejected)
    p._emit(A + '.')
    assert wait_until(lambda: finals(p))
    assert finals(p) == ['干净的定稿']
    assert sources(mt) == [A, A + '.']


def test_final_arriving_while_same_source_is_checked(monkeypatch):
    p, mt, hit = idle_case(monkeypatch, '她写了一本书', hold=True)
    p._emit(A + '.')
    p._pend_gen += 1
    mt.gate.set()
    assert wait_until(lambda: finals(p))
    assert finals(p) == ['她写了一本书。']
    assert sources(mt) == [A]


@pytest.mark.parametrize('revision', ['She never wrote a book', 'She wrote a book?', A + ' at school'])
def test_prechecked_text_does_not_survive_revision(monkeypatch, revision):
    p, mt, hit = idle_case(monkeypatch, lambda s, opts: '错误的预览' if s == A else '校正后的意思')
    assert wait_until(lambda: hit.confirmed)
    p._emit(revision)
    assert wait_until(lambda: finals(p))
    assert finals(p) == ['校正后的意思']
    assert sources(mt) == [A, revision]


def test_dropping_a_slot_interrupts_ongoing_check(monkeypatch):
    p, mt, hit = idle_case(monkeypatch, '草稿', hold=True)
    p._drop_pending_slot()
    mt.gate.set()
    assert wait_until(lambda: not p._gpu_lock.locked())
    assert not hit.confirmed
    assert not p._fast_done and not finals(p)
