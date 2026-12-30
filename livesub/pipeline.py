"""采集与推理管线：launchd 采集助手 → 环形音频缓冲 → 句子机 → 双层翻译。

线程模型：read_loop / 句子机 / 精修翻译 三线程；
MLX 模型共享 GPU 锁。流式 Core ML 识别独立运行，不占 MLX 的 GPU 锁。
"""

import gc
import os
import queue
import re
import select as _select
import subprocess
import shlex
import stat
import threading
import time

import numpy as np

from .config import (AGENT_LABEL, AGENT_SCRIPT, AUDIO_FIFO, APP_SUPPORT, SCCAP, SR,
                     Tuning, load_config, resolve_mt, save_config)
from .terms import guessed_duration, translation_terms
from .parakeet import Parakeet, StreamAudio, StreamingText, completes_time_phrase
from .models import (COREML_ASRS, UNIFIED_ASR, DEFAULT_ASR, DEFAULT_MT, LITE_MT,
                     canonical_mt, resolve_model, uses_refinement)
from .engines import ASR, HyTranslator, Translator
from .sentence import SentenceMachine, is_mostly_cjk


class PauseSampler:
    """说话人真实停顿采样（静音阈值自适应的数据来源）。
    旧采法在收敛收段那一刻记"距上次有声多久"——量到的是收敛耗时而不是停顿全长
    （样本被截在 ~1s），且快语速下收敛路径几乎不触发（实测零样本、阈值恒为默认）。
    新采法：收段时说话人确已停顿 → 记下停顿起点；等下一次有声才得到停顿全长。"""

    def __init__(self, min_gap, clip=None, keep=8):
        self.samples = []
        self.min_gap = min_gap
        self.clip = clip      # 停顿超过它按它计：视频里的长间歇不该把"句尾停顿"的中位数带偏
        self.keep = keep
        self._start = None

    def arm(self, now, last_loud):
        """收段且说话人已停顿：开始量这次停顿（连续收段以最近一次为准）"""
        if last_loud > 0 and now - last_loud > self.min_gap:
            self._start = last_loud

    def observe(self, last_loud):
        """每拍调用：停顿结束（再次有声）→ 落一个全长样本；没停顿可量则无操作"""
        if self._start is not None and last_loud > self._start:
            gap = last_loud - self._start
            self.samples = (self.samples + [min(gap, self.clip) if self.clip else gap])[-self.keep:]
            self._start = None


_LINKS = frozenset('and or the a an of to for with from in on at by that which my our your their'.split())


class _Superseded(Exception):
    """Stop GPU decoding when ASR replaces, rather than extends, the source."""


class _PreviewOnly(tuple):
    """Draft stays immutable. A separate, unbiased decode may finish early."""

    scheduled = False
    confirmed = None
    rejected = False


class Pipeline:
    def __init__(self, args, ui_q):
        self.args = args
        self.ui_q = ui_q
        self.sent_q = queue.Queue()   # 完整句子 → 精修翻译
        self.asr = None
        self.mt = None
        self.mt_fast = None
        self.proc = None
        self.running = False
        self.loading = False
        self._workers_started = False
        # GPU 全局锁：仅 MLX 模型调用串行（并发交错 = MLX generate 挂死）
        self._gpu_lock = threading.Lock()
        self._stream_waiting = 0     # 流式工作（识别/跟译）等待计数：精修见之让路
        self._session = threading.RLock()
        self._inflight = None
        self._latest = None
        self._pend_ts = 0.0
        self.last_error = ''
        self.on_failure = None
        self.on_translation_error = None
        self._warned = False
        self._sampled_pause = self._previous_pause = False
        self._preview_at = 0.0
        self._capture_lock = threading.Lock()
        self._asr_cost = 0.0         # 最近一拍识别总耗时（诊断日志用）
        self._asr_wait = 0.0         # 最近一拍识别等锁耗时
        self._pause_cut = self._previous_cut = 0
        self._trimmed_loud = 0.0
        self._asr_t0 = 0.0           # 最近一次识别调用的音频截止时刻（此后的音频假设没听过）
        self._since_asr = 0          # 识别截止后新进缓冲的采样数（收段重新开窗时必须留下的部分）
        self._pend_gen = 0           # 待发文本代号：待发槽每作废一次+1（跟译结果凭它认主）
        self._fast_done = {}         # 跟译结果 {句槽: (源文本, 译文)}——同模型精修直接复用
        self._silent_restarted = 0.0 # SCK静默假死重启冷却
        self._pend_ok_ts = 0.0       # 落定残余上次变化时刻（收敛判停计时）
        self._pend_show = ''         # 当前上屏的流式残句（变化检测/撤回判定）
        self._pend_ok_prev = ''
        self._pend_ok_show = ''
        self._pend_live_prev = ''
        self._mt_committed = ''
        self._preview_source = None
        self._recent = {}
        self._prior_clause = {}
        self._english = StreamingText()
        self._sseq = 0
        self._gen = 0                 # 读取线程世代号：快速重启时旧线程自杀
        self.machine = SentenceMachine()   # 实例级：跨会话可复位
        self._utt = np.zeros(0, dtype=np.int16)   # 当前句子音频（持续生长，最长14s）
        self._live_lock = threading.Lock()
        self._capture_frame = int(SR * 0.01)  # 16 kHz 回环初始 10 ms，首包后按实际长度更新
        self._last_loud = 0.0
        self._stream_quiet = None
        self.logf = open(args.log, 'a', encoding='utf-8') if getattr(args, 'log', None) else None
        # 引擎配置：CLI 参数 > 配置文件 > 默认
        cfg = load_config()
        self.T = Tuning.from_config(cfg)
        self.args.mt = canonical_mt(getattr(args, 'mt', None) or cfg.get('mt') or DEFAULT_MT)
        self.args.asr = getattr(args, 'asr', None) or cfg.get('asr') or DEFAULT_ASR
        self.args.to = getattr(args, 'to', None) or cfg.get('to') or 'Chinese'
        self._pauses = PauseSampler(self.T.pause_min_sec, clip=self.T.silence_max_sec)   # 说话人真实停顿样本

    def _can_finish(self, hyp):
        # Require silence in the *sampled* signal. Wall-clock time spent waiting
        # for a translation cannot turn a mid-word snapshot into a sentence end.
        if not hyp.rstrip().endswith(('.', '.”', '."', ".'")):
            return True
        return self._sampled_pause or (
            self._previous_cut and self._previous_pause and hyp == self.machine.prev_hyp) or (
            self._last_loud > 0 and self._asr_t0 - self._last_loud >= self.T.period_pause_sec)

    def _sil_flush_sec(self):
        """静音断句阈值自动推导：说话人真实句尾停顿中位数×0.8（安全网应略早于
        惯常停顿收尾），限幅[0.8,2.0]s防句中换气被剁；样本不足退回手调默认"""
        if len(self._pauses.samples) < 3:
            return self.T.silence_flush_sec
        s = sorted(self._pauses.samples)
        med = s[len(s) // 2]
        return max(self.T.silence_min_sec, min(self.T.silence_max_sec, med * 0.8))

    # ─── 引擎构建 ───
    def _build_mt(self):
        translator = HyTranslator if self.args.mt == LITE_MT else Translator
        return translator(resolve_mt(self.args.mt), target=self.args.to)

    def _build_fast_mt(self):
        """流式跟译层（双层翻译）：主层9B太慢 → 跟译用2B，句末定格用主层精修"""
        if not uses_refinement(self.args.mt):
            return self.mt
        p = resolve_model('2B')
        if not p:
            return self.mt
        try:
            return Translator(p, target=self.args.to)
        except Exception as e:
            print(f'[mt] 快层(2B)加载失败，退回主层: {e}', flush=True)
            return self.mt

    # ─── 状态与生命周期 ───
    def state(self, text):
        self.ui_q.put(('state', text, '', 0))

    def start_async(self, on_done=None):
        if self.running or self.loading:
            return
        self.loading = True
        threading.Thread(target=self._start_sync, args=(on_done,), daemon=True).start()

    def _start_sync(self, on_done):
        self.loading = True
        self.last_error = ''
        stop_ticker = threading.Event()
        fd = None
        try:
            t0 = time.time()

            def tick():
                while not stop_ticker.wait(5):
                    self.state(f'正在准备本地模型，已用 {time.time()-t0:.0f} 秒…')
            if self.asr is None:
                self.state('模型加载中…')
                threading.Thread(target=tick, daemon=True).start()
                if self.args.asr in COREML_ASRS:
                    path = resolve_model(self.args.asr)
                    if not path:
                        raise RuntimeError('缺少英语流式语音模型，请先下载')
                    self.asr = Parakeet(path, unified=self.args.asr == UNIFIED_ASR)
                else:
                    self.asr = ASR(resolve_model(self.args.asr) or self.args.asr)
            elif self.args.asr in COREML_ASRS:
                try:
                    self.asr.reset()
                except (OSError, RuntimeError, ValueError) as exc:
                    self.asr.close()
                    self.asr = None
                    raise RuntimeError('英语识别助手已断开，请重新开始字幕。') from exc
            if self.mt is None:
                self.state('翻译模型加载中…')
                self.mt = self._build_mt()
                self.mt_fast = self._build_fast_mt()
            stop_ticker.set()
            # 采集由 launchd 助手完成，收到第一包 PCM 才能向用户报告成功。
            if not os.path.exists(SCCAP):
                raise RuntimeError(f'找不到采集器 {SCCAP}')
            self.state('正在连接系统音频，请在系统弹窗中允许录制…')
            fd = self._open_capture()
            self._reset_session_state()
            self.state('系统音频已连接，请播放有声音的视频或播客。')   # 会话边界：触发 slots 复位（seq 已归零，链路对齐）
            # 竞态铁律：running 先置位再放线程；世代号让快速重启时旧读取线程自杀
            self.running = True
            threading.Thread(target=self._read_loop, args=(self._gen, fd), daemon=True).start()
            fd = None
            if not self._workers_started:
                threading.Thread(target=self._mt_worker, daemon=True).start()
                threading.Thread(target=self._partial_worker, daemon=True).start()
                self._workers_started = True
        except Exception as e:
            if fd is not None:
                os.close(fd)
                self._remove_capture_agent()
            self.running = False   # 半途失败不得悬空"监听中"假象
            print(f'[start] 失败: {e}', flush=True)
            self.last_error = str(e)
            self.state(f'启动失败: {e}')
        finally:
            stop_ticker.set()      # P1：加载抛异常时 ticker 永久泄漏刷屏
            self.loading = False
            if on_done:
                on_done()

    def _reset_session_state(self):
        with self._session:
            self._gen += 1
            self._warned = False
            self._inflight = self._latest = None
            self._pend_gen += 1
            self._pend_live_prev = ''
            self._pend_ok_ts = self._pend_ts = time.time()
            self._pauses = PauseSampler(self.T.pause_min_sec, clip=self.T.silence_max_sec)
            while True:
                try:
                    self.sent_q.get_nowait()
                except queue.Empty:
                    break
            self._clear_session()

    def _clear_session(self):
        """每次开始字幕时复位会话状态（P0：_sseq 不复位 × slots 清 disp = 永久空白）"""
        self._recent = {}
        self._prior_clause = {}
        self._english = StreamingText()
        self._sseq = 0
        self._pend_show = ''
        self._pend_ok_prev = ''
        self._pend_ok_show = ''
        self._mt_committed = ''
        self._preview_source = None
        self._sampled_pause = self._previous_pause = False
        self._preview_at = 0.0
        self._last_loud = 0.0
        self._stream_quiet = None
        self._trimmed_loud = 0.0
        self._fast_done = {}
        self._asr_t0 = 0.0
        self._pause_cut = self._previous_cut = 0
        self.machine.reset()
        with self._live_lock:
            self._utt = np.zeros(0, dtype=np.int16)
            self._since_asr = 0

    def stop(self):
        with self._session:
            self.running = False
            self._gen += 1
            self._latest = None
        self._remove_capture_agent()

    # ─── launchd 采集助手 ───
    def _open_capture(self):
        """等待首包，拒绝授权或助手崩溃时返回可操作的错误。"""
        self._ensure_capture_agent()
        fd = None
        try:
            fd = os.open(AUDIO_FIFO, os.O_RDONLY | os.O_NONBLOCK)
            # FIFO 写端在授权时仍打开。写端关闭与正常入流都会触发可读，
            # 用 FIONREAD 区分，保留首包给实际读取线程。
            import array
            import fcntl
            import termios
            ready, _, _ = _select.select([fd], [], [], self.T.idle_restart_sec)
            count = array.array('i', [0])
            fcntl.ioctl(fd, termios.FIONREAD, count, True)
            if not ready or not count[0]:
                raise RuntimeError('没有收到系统音频。请到“隐私与安全性 → 屏幕与系统音频录制”'
                                   '允许实时字幕或 sccap，退出重开后再试。')
            return fd
        except Exception:
            if fd is not None:
                os.close(fd)
            self._remove_capture_agent()
            raise

    def _restart_capture(self, gen):
        with self._capture_lock:
            if self.running and self._gen == gen:
                self._ensure_capture_agent()

    def _ensure_capture_agent(self):
        """采集走 launchd 助手（脱离 App 进程树）：App 树内采集会被系统在 ~1.8s 后静默掐断。"""
        os.makedirs(APP_SUPPORT, exist_ok=True)
        if os.path.lexists(AUDIO_FIFO) and not stat.S_ISFIFO(os.lstat(AUDIO_FIFO).st_mode):
            raise RuntimeError('系统音频通道异常，请检查应用支持目录中的 audio.fifo。')
        if not os.path.exists(AUDIO_FIFO):
            os.mkfifo(AUDIO_FIFO, 0o600)
        mode = '' if getattr(self.args, 'picker', False) else '--direct'
        with open(AGENT_SCRIPT, 'w') as f:
            f.write('#!/bin/zsh\n'
                    '# LiveSubtitle 采集助手（launchd 会话任务；App 停止/退出时移除）\n'
                    f'exec {shlex.quote(SCCAP)} {mode} '
                    f'> {shlex.quote(AUDIO_FIFO)} '
                    f'2>> "$HOME/Library/Logs/live-subtitle.log"\n')
        os.chmod(AGENT_SCRIPT, 0o755)
        subprocess.run(['launchctl', 'remove', AGENT_LABEL], capture_output=True)
        r = subprocess.run(['launchctl', 'submit', '-l', AGENT_LABEL, '-p', AGENT_SCRIPT],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError('系统音频采集器启动失败，请重新打开实时字幕再试。')
        else:
            print(f'[{time.strftime("%H:%M:%S")}][cap] 采集助手已由 launchd 拉起', flush=True)

    def _remove_capture_agent(self):
        with self._capture_lock:
            subprocess.run(['launchctl', 'remove', AGENT_LABEL], capture_output=True)

    # ─── 音频读取 ───
    def _utt_len(self):
        with self._live_lock:
            return len(self._utt)

    def _unheard_speech(self):
        """识别假设没听到的有声音频是否还在进：上次识别调用之后仍有声 = 说话人在继续，
        而假设滞后于嘴（实测 0.3-0.7s）。此时收段不能把缓冲裁到只剩尾巴"""
        return self._asr_t0 > 0 and self._last_loud > self._asr_t0

    def _reopen_window(self):
        """收段后重新开窗（缓冲起点 = 下一假设的起点）。留多少取决于有没有识别假设
        没听到的有声音频：有 → 正好留下那一段（不多留：截止点之前的音频假设都听过了，
        再留一截会让同一个词前后两窗各听半截而重复）；没有 → 只留 reset_tail 护词头。
        旧版一律只留 reset_tail：强制断句砍在说话中时，识别滞后里的词只存在于音频中，
        这一刀就丢了（实测 160 词丢 11 词，10 词由此造成）"""
        with self._live_lock:
            unheard = self._unheard_speech()
            if not unheard:
                self._trimmed_loud = self._last_loud
            keep = self._since_asr if unheard else int(SR*self.T.reset_tail_sec)
            self._utt = self._utt[-keep:] if keep > 0 else self._utt[:0]
            self._since_asr = len(self._utt)   # 留下的都算"没进过假设"
            self._asr_t0 = 0.0
            self._pause_cut = self._previous_cut = 0
            self._sampled_pause = self._previous_pause = False

    def _drop_pending_slot(self):
        """待发槽作废：屏上那份流式残句已不代表任何将发出的内容（被 ASR 整体撤回 /
        收段时当了碎渣丢掉）→ 清掉；并换代——在飞的跟译结果凭旧代号不再落槽"""
        self._pend_gen += 1
        self._mt_committed = ''
        self._preview_source = None
        self._latest = None
        self._fast_done.pop(self._sseq + 1, None)
        self._prior_clause.pop(self._sseq + 1, None)
        self.ui_q.put(('pclear', '', '', self._sseq + 1))

    def _read_loop(self, gen, initial_fd=None):
        stream = (StreamAudio(self.T.rms_loud, self.T.loud_gate_sec)
                  if isinstance(self.asr, Parakeet) else None)
        eof_count = 0
        while self.running and gen == self._gen:   # 世代号：快速重启时旧线程自灭（防双读者瓜分音频）
            try:
                fd = initial_fd if initial_fd is not None else os.open(
                    AUDIO_FIFO, os.O_RDONLY | os.O_NONBLOCK)
                initial_fd = None
            except FileNotFoundError:
                time.sleep(2)
                continue
            try:
                spare = b''
                last_data = time.time()
                while self.running and gen == self._gen:
                    try:
                        r, _, _ = _select.select([fd], [], [], 10)
                        if not r:
                            if time.time() - last_data > self.T.idle_restart_sec:
                                print('[cap] 60秒无数据，重启采集助手', flush=True)
                                self._restart_capture(gen)
                                last_data = time.time()
                            continue
                        raw = os.read(fd, 65536)
                    except BlockingIOError:
                        time.sleep(0.2)   # 伪可读：歇一下继续，绝不能让线程死
                        continue
                    if not raw or self._gen != gen or not self.running:
                        break   # EOF
                    eof_count = 0
                    last_data = time.time()
                    # A pipe read can end halfway through an int16. Dropping
                    # that byte would corrupt every subsequent sample.
                    raw = spare + raw
                    end = len(raw) & ~1
                    raw, spare = raw[:end], raw[end:]
                    if not raw:
                        continue
                    pcm = np.frombuffer(raw, dtype=np.int16)
                    if stream is not None:
                        pcm = stream.feed(pcm)
                        loud = False
                    else:
                        loud = float(np.sqrt(np.mean((pcm.astype(np.float32)/32768.0)**2))) > self.T.rms_loud
                    # SCK静默假死自愈：数据在流但90s零声压（frames涨peak冻形态）——
                    # 旧的"60s无数据"看门狗对此失明。前置"曾有过声音"排除刚启动的
                    # 正常安静；真长静音（暂停视频）误触发由300s冷却兜底
                    if (self._last_loud > 0
                            and time.time() - self._last_loud > 90
                            and time.time() - self._silent_restarted > 300):
                        print(f'[{time.strftime("%H:%M:%S")}][cap] 数据流在但90s无声，'
                              f'疑似SCK静默假死，重启采集助手', flush=True)
                        self._restart_capture(gen)
                        self._silent_restarted = time.time()
                    with self._live_lock:
                        if self._gen != gen or not self.running:
                            break
                        self._capture_frame = len(pcm)
                        if stream is not None:
                            if stream.quiet is None:
                                continue
                            self._stream_quiet = stream.quiet / SR
                            self._last_loud = time.time() - self._stream_quiet
                            if not len(pcm):
                                continue
                        elif loud:
                            self._last_loud = time.time()
                        elif not self._last_loud:
                            # Waiting for the first word must not use up a
                            # speaker's entire window before they even start.
                            tail = max(1, int(SR * self.T.reset_tail_sec))
                            self._utt = np.concatenate((self._utt, pcm))[-tail:]
                            self._since_asr = len(self._utt)
                            continue
                        self._utt = np.concatenate((self._utt, pcm))[-int(SR*self.T.utt_cap_sec):]
                        self._since_asr += len(pcm)
            except Exception as e:
                print(f'[cap] 读取异常（线程自保重启轮次）: {type(e).__name__}: {e}', flush=True)
                time.sleep(1)
            finally:
                try:
                    os.close(fd)
                except Exception:
                    pass
            if self.running and gen == self._gen:
                # EOF 指数退避：sccap 冷启动>2s 时别把刚拉起的健康助手 remove 掉
                eof_count += 1
                backoff = min(2 * (1.6 ** min(eof_count, 6)), 30)
                print(f'[cap] 采集流结束，{backoff:.0f}s 后重连…', flush=True)
                if eof_count > 1:
                    with self._session:
                        if self.running and gen == self._gen:
                            self.stop()
                            self.last_error = '系统音频已断开。请检查采集权限，再点“开始字幕”。'
                            self.state(self.last_error)
                            if self.on_failure:
                                self.on_failure()
                    return
                self._restart_capture(gen)
                time.sleep(backoff)

        if initial_fd is not None:
            os.close(initial_fd)

    # ─── 句子机（文本驱动断句 + 双层流式翻译）───
    def _pause_boundary(self, pcm):
        """整段检查句尾附近的短暂静音，不能要求识别恰好踩在停顿上。
        上一拍可能已听见下一个词的开头而尚未识别。保留静音之后的全部语音。
        """
        tail = int(SR * self.T.reset_tail_sec)
        if not tail or len(pcm) < tail:
            return 0
        recent = pcm[-max(tail, int(SR * self.T.pause_min_sec)):]
        energy = np.concatenate(([0.], np.cumsum(recent ** 2, dtype=np.float64)))
        quiet = np.flatnonzero(energy[tail:] - energy[:-tail] <= tail * self.T.rms_loud**2)
        if len(quiet):
            return len(pcm) - len(recent) + int(quiet[-1]) + tail
        frame = min(tail, self._capture_frame)
        return len(pcm) if np.mean(pcm[-frame:]**2) <= self.T.rms_loud**2 else 0

    def _recognize(self, gen):
        with self._live_lock:
            # Don't decode the retained word tail again in a newly empty window.
            if self._trimmed_loud and self._last_loud <= self._trimmed_loud:
                return ''
            if len(self._utt) <= int(SR * self.T.min_utt_sec):
                return ''
            if (time.time() - self._last_loud >= self.T.loud_gate_sec
                    and not self._unheard_speech()):
                return ''
        self._stream_waiting += 1
        t0 = time.monotonic()
        try:
            with self._gpu_lock:
                # 排队时音频仍在增长。拿到 GPU 后再取一窗，避免从旧快照开始识别。
                self._asr_wait = time.monotonic() - t0
                with self._session:
                    if gen != self._gen or not self.running:
                        return ''
                    with self._live_lock:
                        limit = int(SR * self.T.asr_window_sec)
                        pcm = self._utt[-limit:].astype(np.float32) / 32768.0
                        self._asr_t0, self._since_asr = time.time(), 0
                        # Check short frames, not the mean over the entire gap:
                        # a quiet word inside a long pause must not disappear.
                        frame = SR // 100
                        n = max(1, round(self.T.period_pause_sec * 100)) * frame
                        self._previous_pause = self._sampled_pause
                        self._sampled_pause = len(pcm) >= n and bool(np.all(
                            np.mean(pcm[-n:].reshape(-1, frame) ** 2, axis=1) <= self.T.rms_loud**2))
                        # 记住本拍末尾的实际停顿。只有下一拍也确认这里是句末才能裁窗。
                        self._previous_cut, self._pause_cut = self._pause_cut, 0
                        if len(self._utt) <= limit:
                            self._pause_cut = self._pause_boundary(pcm)
                        prefix = self.machine.committed_prefix() if len(self._utt) <= limit else ''
                if hasattr(self.asr, 'recognize'):
                    return self.asr.recognize(pcm, prefix) or ''
                return self.asr(pcm) or ''
        finally:
            self._asr_cost = time.monotonic() - t0
            self._stream_waiting -= 1

    def _stream_tick(self, gen, engine):
        # Consume each new sample once. The helper owns the overlap and recurrent
        # state, so never resubmit a retained Qwen tail or wait for MLX here.
        with self._session:
            if not self.running or gen != self._gen or engine is not self.asr:
                return
            with self._live_lock:
                n = self._since_asr
                # Continue ticking the pending sentence through a gated
                # pause, without feeding empty audio into Core ML.
                if not self._last_loud or (not n and not self._english.text):
                    return
                quiet = self._stream_quiet
                if quiet is None:  # direct PCM input (e.g. benchmark)
                    quiet = time.time() - self._last_loud
                reset = n > len(self._utt)
                data = self._utt[-n:]
                self._since_asr = 0
                self._utt = self._utt[:0]
        if reset:
            engine.reset()
        start = time.monotonic()
        pieces = engine.feed(data) if len(data) else []
        with self._session:
            if not self.running or gen != self._gen or engine is not self.asr:
                return
            self._asr_cost = time.monotonic() - start
            self._asr_wait = 0.
            sentences, preview = self._english.push(pieces, time.monotonic(), quiet)
            for sentence in sentences:
                # Right-hand evidence may move a few words into the next
                # sentence. For a prefix split keep the current translation
                # until its final arrives, never flash the previous sentence.
                if (self._pend_show and not sentence.startswith(self._pend_show)
                        and not self._pend_show.startswith((sentence + ' ', sentence.rstrip(' .,') + ' '))):
                    self.ui_q.put(('pclear', '', '', self._sseq + 1))
                self._emit(sentence)
                self._pend_show = ''
                self._pend_gen += 1
            if preview:
                # A previously stable trailing word can gain another subword.
                # Keep the old line until the replacement is ready.
                if self._pend_show.startswith(preview + ' '):
                    # A formerly complete word gained a suffix. Invalidate
                    # its in-flight result without erasing the visible caption.
                    self._preview_source = (self._gen, self._sseq + 1, self._pend_gen,
                                            self.args.to, preview)
                    self._latest = None
                    return
                if preview != self._pend_show:
                    self.ui_q.put(('pen', preview, self._pend_gen, self._sseq + 1))
                    self._pend_show = preview
                self._follow(preview)

    def _partial_worker(self):
        while True:
            time.sleep(min(.024, self.T.tick_sec) if isinstance(self.asr, Parakeet) else self.T.tick_sec)
            if not self.running or self.asr is None:
                continue
            gen = self._gen
            try:
                engine = self.asr
                if isinstance(engine, Parakeet):
                    self._stream_tick(gen, engine)
                    continue
                hyp = self._recognize(gen)
                with self._session:
                    if gen != self._gen or not self.running:
                        continue
                    self._pauses.observe(self._last_loud)
                    self._apply_hypothesis(hyp)
            except Exception as exc:
                if isinstance(engine, Parakeet):
                    with self._session:
                        if gen == self._gen and self.running and self.asr is engine:
                            self.stop()
                            self.asr = None
                            engine.close()
                            self.last_error = '英语识别助手中断，请重新开始或切换到标准识别。'
                            self.state(self.last_error)
                            if self.on_failure:
                                self.on_failure()
                    continue
                print(f'[asr] 识别异常: {type(exc).__name__}: {exc}', flush=True)

    def _same_source(self, preview, final):
        if preview == final:
            return True
        # Hy-MT3 may rewrite a term just because ASR supplied a late period.
        # Never extend this to a question, a decimal, or an abbreviation.
        return (self.args.to == 'Chinese' and isinstance(self.mt, HyTranslator)
                and final == preview + '.' and ' ' in preview
                and re.search(r'[a-z]{2}$', preview) is not None
                and StreamingText._end(final))

    def _reuse_translation(self, hit, final):
        if not hit or self.mt_fast is not self.mt:
            return None
        if isinstance(hit, _PreviewOnly):
            if not hit.confirmed:
                return None
            hit = (hit[0], hit.confirmed)
        source, zh = hit
        if not self._same_source(source, final):
            return None
        if (self.args.to == 'Chinese' and isinstance(self.mt, HyTranslator)
                and any(mark in zh for mark in ('…', '..', '⚠', '�'))):
            return None
        if source == final:
            return zh
        # Only completed translations, never a streamed prefix or ellipsis.
        zh = zh.strip()
        if (not is_mostly_cjk(zh) or '…' in zh or '..' in zh or '⚠' in zh
                or not (zh[-1].isalnum() or zh.endswith('。'))):
            return None
        return zh if zh.endswith('。') else zh + '。'

    def _still_current(self, req):
        # While a GPU request is in flight ASR can replace a word in the
        # same slot. Extensions remain useful, revisions must not land late.
        source = self._preview_source
        if not source or source[:4] != req[:4]:
            return True
        old, latest = req[-1], source[-1]
        return (old == latest or latest.startswith(old + ' ')
                or old.rstrip(' .,，。') == latest.rstrip(' .,，。'))

    def _check_on_idle(self, req, now):
        """Use a pause to start the exact serial pass that a final would need."""
        gen, seq, token, target, text = req
        hit = self._fast_done.get(seq)
        if (not isinstance(hit, _PreviewOnly) or hit.scheduled
                or self._inflight or self._stream_waiting or self._gpu_lock.locked()
                or not self.sent_q.empty()
                or target != 'Chinese' or not isinstance(self.mt, HyTranslator)
                or self.mt_fast is not self.mt or not self._same_source(hit[0], text)
                or (now - self._preview_at < .34 and not text.endswith('.'))):
            return
        # Mark the entry before scheduling so repeated audio ticks cannot
        # enqueue duplicate work. A new generation discards the entry itself.
        hit.scheduled = True
        threading.Thread(target=self._confirm, args=(req, hit), daemon=True).start()

    def _remember_context(self, seq):
        # Expire context across a pause, not in the middle of a slow
        # sentence. Called under _session before scheduling any GPU work.
        prior, at = self._prior_clause.get(seq, ('', None))
        if at is not None:
            self._prior_clause[seq] = (prior if time.monotonic() - at < 12 else '', None)

    def _translate(self, mt, text, seq, **options):
        if isinstance(mt, HyTranslator) and self.args.to == 'Chinese':
            prior, _ = self._prior_clause.get(seq, ('', None))
            terms = translation_terms(text, prior)
            if terms:
                # Never reuse an ungrounded old prefix in a new domain.
                options.pop('prefer', None)
                options.pop('draft', None)
                options['terms'] = terms
        return mt(text, **options)

    def _confirm(self, req, hit):
        gen, seq, token, target, _ = req
        original = hit[0]

        def check(_prefix=None):
            # Yield on the next token if the source grows, the next preview
            # needs the GPU, or a different sentence has to be finalised.
            with self._session:
                if (self._gen != gen or self.args.to != target
                        or self._fast_done.get(seq) is not hit):
                    raise _Superseded
                if seq <= self._sseq:
                    if self._same_source(original, self._recent.get(seq)):
                        return
                elif (not self._stream_waiting and self.sent_q.empty()
                      and self._pend_gen == token and self._preview_source
                      and self._preview_source[:4] == req[:4]
                      and self._same_source(original, self._preview_source[4])):
                    return
                raise _Superseded

        try:
            if not self._gpu_lock.acquire(blocking=False):
                hit.scheduled = False
                return
            try:
                check()
                self.mt.target = target
                # No candidate, no preference and no UI writes. Only the
                # final worker may publish this translation after ASR commits.
                value = self._translate(self.mt, original, seq, on_prefix=check)
                check()
                if self._reuse_translation((original, value), original) and is_mostly_cjk(value):
                    hit.confirmed = value
                else:
                    # Do not repeat this same failed validation on a late
                    # period. Re-translate the full punctuated source instead.
                    hit.rejected = True
            finally:
                self._gpu_lock.release()
        except _Superseded:
            pass
        except Exception as exc:
            # Optional preflight failed. Leave the regular final path intact.
            print(f'[mt-check] {type(exc).__name__}', flush=True)

    def _follow(self, text):
        """在途只保留一个任务，忙时合并到最新文本，不按历史节拍排队。"""
        if self.mt is None:
            return
        self._remember_context(self._sseq + 1)
        req = (self._gen, self._sseq + 1, self._pend_gen, self.args.to, text)
        self._preview_source = req
        previous = self._mt_committed
        now = time.monotonic()
        if previous and previous[:4] == req[:4]:
            old = previous[-1]
            # Coalesce cosmetic preview changes. Finals have stricter checks.
            if old.rstrip(' .,，。') == text.rstrip(' .,，。'):
                self._latest = None
                self._check_on_idle(req, now)
                return
            wait = self.T.preview_wait_sec
            if isinstance(self.asr, Parakeet):
                wait = min(.37, wait)
                # A dangling article or conjunction can rewrite the entire
                # preceding clause. Defer only this incomplete addition. The
                # streaming worker calls us on quiet ticks too.
                stem = old.rstrip(' ,')
                if text.startswith((stem + ' ', stem + ', ')) and len(stem.split()) >= 3:
                    added = text[len(stem):].lstrip(', ').lower().split()
                    if added and all(w in _LINKS for w in added):
                        # Prepositions can finish a clause ("a friend I rely on").
                        wait = .72 if added[-1] in {'and', 'or', 'the', 'a', 'an'} else .37
                        if now - self._preview_at < wait:
                            self._latest = None
                            return
                    elif added and added[-1] not in _LINKS and (
                            old.split()[-1].lower() in _LINKS or completes_time_phrase(text)):
                        # Don't wait twice once a count or ordinal gets its unit.
                        wait = .18
            if (len(old.split()) >= 5 and text.startswith(old.rstrip(' .,') + ' ')
                    and len(text.split()) <= len(old.split()) + 2
                    and now - self._preview_at < wait):
                self._latest = None
                return
        if self._inflight is not None:
            self._latest = req
            return
        self._preview_at = now
        done = threading.Event()
        self._inflight = (req, done)
        self._mt_committed = req
        threading.Thread(target=self._run_follow, args=(req, done), daemon=True).start()

    @staticmethod
    def _preferred_prefix(hit, text):
        # A translation can change direction near its end. Only nudge the
        # start of a growing English phrase; never constrain corrections.
        if not hit or text.endswith(('.', '?', '!', ':', ';')):
            return None
        source, draft = hit
        if (not text.startswith(source + ' ') or len(source.split()) < 4
                or not source.isascii() or not is_mostly_cjk(draft)):
            return None
        # An unchanged introductory "but" is not a new reversal.
        scope = text[4:] if len(source.split()) >= 6 and source.lower().startswith('but ') else text
        if re.search(r"(?i)\d|n['’]t\b|\b(?:not|no|never|without|neither|nor|except|but|instead|only)\b", scope):
            return None
        if any(mark in draft for mark in ('…', '..', '⚠', '�')):
            return None
        core = draft.rstrip('。，、！？…,.!? ')
        if len(core) < 7 or re.search(r'[0-9⚠]', core):
            return None
        return core[:-3]

    def _preview_writer(self, req):
        """Only extend the last visible Chinese prefix. Rewrites wait for completion."""
        gen, seq, token, target, _ = req
        shown = self._fast_done.get(seq, ('', ''))[1].rstrip('。.')
        last = 0.

        def write(prefix):
            nonlocal shown, last
            # Check even when the next token would be hidden by the UI throttle.
            # Do not cancel the identical draft the final worker is waiting on.
            active = self._inflight
            if active and active[0] == req and not self._still_current(req):
                raise _Superseded
            now = time.monotonic()
            # Count the actual extension. A comma and a single character
            # should not occupy the next update by themselves.
            extension = prefix[len(shown):].lstrip('，。；、：！？,.:; ')
            if (len(extension) < (2 if shown else 4)
                    or not prefix.startswith(shown) or now - last < .12
                    or not is_mostly_cjk(prefix) or prefix[-1].isascii()
                    or guessed_duration(req[-1], prefix)):
                return
            with self._session:
                if (self._gen == gen and self.args.to == target and self._pend_gen == token
                        and self._sseq + 1 == seq and self._mt_committed == req
                        and self._still_current(req)):
                    self.ui_q.put(('pzh', token, prefix, seq))
                    last, shown = now, prefix

        return write

    def _run_follow(self, req, done):
        gen, seq, token, target, text = req
        zh = ''
        accelerated = False
        try:
            if target == 'Chinese' and is_mostly_cjk(text):
                zh = text
            else:
                self._stream_waiting += 1
                try:
                    with self._gpu_lock:
                        if self._gen != gen or self.args.to != target:
                            return
                        # ASR may have advanced while this preview waited behind
                        # the GPU lock. Already committed work is only useful
                        # if the final worker can reuse this very translation.
                        if (token != self._pend_gen or seq <= self._sseq) and (
                                not self._same_source(text, self._recent.get(seq))
                                or self.mt_fast is not self.mt):
                            return
                        if self._latest and self._latest[:4] == req[:4]:
                            return
                        mt = self.mt_fast or self.mt
                        mt.target = target
                        if (target == 'Chinese' and isinstance(self.asr, Parakeet)
                                and isinstance(mt, Translator)):
                            options = {}
                            if isinstance(mt, HyTranslator):
                                hit = self._fast_done.get(seq)
                                if (hit and not text.endswith(('.', '?', '!', ',', ';', ':'))
                                        and text.startswith(hit[0] + ' ') and len(hit[1]) >= 8
                                        and text.split()[-1].lower() not in _LINKS
                                        and getattr(getattr(mt, 'model', None), 'model_type', '') == 'hunyuan_v1_dense'):
                                    accelerated = True
                                    options['draft'] = hit[1].rstrip('。，…,. ')
                                preferred = self._preferred_prefix(hit, text)
                                if preferred:
                                    options['prefer'] = preferred
                                    # A provisional prefix can bias even a
                                    # short, non-batched continuation.
                                    if isinstance(hit, _PreviewOnly):
                                        accelerated = True
                            zh = self._translate(mt, text, seq, on_prefix=self._preview_writer(req), **options)
                        else:
                            zh = self._translate(mt, text, seq)
                finally:
                    self._stream_waiting -= 1
        except _Superseded:
            pass
        except Exception as exc:
            print(f'[partial-mt] {type(exc).__name__}', flush=True)
        finally:
            with self._session:
                current = (seq == self._sseq + 1 and token == self._pend_gen
                           and self._still_current(req))
                recent = self._recent.get(seq)
                if (gen == self._gen and self.args.to == target and zh
                        and not (target == 'Chinese' and guessed_duration(text, zh))
                        and (current or recent == text or self._reuse_translation((text, zh), recent))
                        and any(c.isalnum() for c in zh)):
                    # A batch can round a near-tie differently. Save it
                    # for the next preview, never as the authoritative final.
                    entry = (text, zh)
                    self._fast_done[seq] = _PreviewOnly(entry) if accelerated else entry
                    for k in [k for k in self._fast_done if k < seq - 2]:
                        del self._fast_done[k]
                    self.ui_q.put(('pzh', token, zh, seq))
                done.set()
                if self._inflight == (req, done):
                    self._inflight = None
                    if not zh:
                        self._mt_committed = ''
                    latest, self._latest = self._latest, None
                    if latest and latest[:4] == (self._gen, self._sseq + 1,
                                                 self._pend_gen, self.args.to):
                        self._follow(latest[-1])

    def _emit(self, sent):
        while self.sent_q.qsize() > self.T.sent_backlog:   # 积压超限（有降档在，极少到达）
            try:
                d_text, d_seq, *_ = self.sent_q.get_nowait()
                print(f'[mt-drop] 积压丢弃: seq={d_seq}', flush=True)
                # 军令兜底：被丢弃的句子不会再有精修，原文顶上充当最终译文，绝不留空
                self.ui_q.put(('fzh', '', '⚠ ' + d_text, d_seq))
            except Exception:
                break
        self._sseq += 1
        self._mt_committed = ''
        self._preview_source = None
        self._latest = None
        # Tie context to this source sequence, not whichever sentence
        # happens to be newest when the GPU becomes available.
        self._remember_context(self._sseq)
        self._prior_clause[self._sseq + 1] = (sent, time.monotonic())
        self._prior_clause.pop(self._sseq - 4, None)
        self._recent[self._sseq] = sent
        self._recent.pop(self._sseq - 2, None)
        self.ui_q.put(('fen', sent, '', self._sseq))
        self.sent_q.put((sent, self._sseq, self._gen, self.args.to))
        if not getattr(self.args, 'menubar', False):
            print(f'[{time.strftime("%H:%M:%S")}][sent] {sent[:50]}', flush=True)

    def _apply_hypothesis(self, hyp):
        machine = self.machine

        previous = machine.prev_hyp
        sents, pending, pend_ok = machine.feed(hyp.strip(), allow_trailing=self._can_finish(hyp))
        if (sents and self._previous_cut and previous
                and machine.committed_prefix() == previous):
            # 两次识别都确认了上一拍末尾的句界，并且那里确实静音。只裁掉确认过的
            # 部分，保留停顿、新一句以及在本拍推理期间进入的全部音频。
            with self._live_lock:
                if self._previous_cut < len(self._utt) < int(SR * self.T.utt_cap_sec):
                    cut = max(0, self._previous_cut - int(SR * self.T.reset_tail_sec))
                    retained = self._utt[self._previous_cut:]
                    self._utt = self._utt[cut:]
                    # A verified quiet tail is context for future speech, not a
                    # fresh utterance. Don't let ASR hallucinate a second line.
                    if (not pending and self._sampled_pause and not self._unheard_speech()
                            and not np.any(np.abs(retained.astype(np.int32)) > self.T.rms_loud * 32768)):
                        self._trimmed_loud = self._last_loud
                    self._pause_cut = max(0, self._pause_cut - cut)
                    machine.reset()
                    machine.feed(pending)
            self._previous_cut = 0
        # 内容收敛（按落定部分判停，时间基准）：落定残余零生长=内容自己宣告
        # 说完。用落定而非活文本判停：背景音下 ASR 振荡改写尾部，活文本一直
        # "变"，用它永远收敛不了；用秒而非拍数：拍长随GPU负载浮动0.1-0.8s，
        # 按拍计数等价阈值会漂 3 倍，按秒计才稳
        if pend_ok != getattr(self, '_pend_ok_prev', None):
            self._pend_ok_ts = time.time()
        self._pend_ok_prev = pend_ok
        if sents:
            # 发布字幕后，采集线程可能已记录下一句话，先保留本次停顿的起点。
            self._pauses.arm(time.time(), self._last_loud)
        for s in sents:
            self._emit(s)
        if pending:
            if pending != self._pend_show or pend_ok != getattr(self, '_pend_ok_show', ''):
                self._pend_show = pending
                self._pend_ok_show = pend_ok
                self._pend_ts = time.time()
            preview = machine.preview()
            self.ui_q.put(('pen', preview, self._pend_gen, self._sseq + 1))
            self._follow(preview)
        elif self._pend_show:
            # 上一拍还在屏上的流式残句被 ASR 整体撤回（假设里再无发射边界之后的词）
            self._pend_show = ''
            self._drop_pending_slot()
        # 断句决策（内容优先）：
        # ① 稳定的内部标点可断句，英文窗尾句号还要有停顿证据
        # ② 落定收敛：残余零生长满 need_sec → 内容说完，立即收段（内容判定，非定时）
        # ③ 静音定时（自适应阈值）：假设振荡（ASR来回改写）时的安全网
        # ④ 12s强制：内存与窗口边界
        # 收敛时长按语言信号分档：落定尾部有逗/顿号=说话人自己标了换气点→0.8s；
        # 无标点拖尾→1.3s（需更多证据）
        # 收敛要双证：落定零生长 + 活文本零变化——ASR抖动改写时落定会停在
        # 抖动点（假冻结），但活文本一直在变；真说完两者都冻结。
        # 抖动零新落定持续3s → 强收（说完或无望，都该收段）
        _tailref = pend_ok or pending
        need_sec = (self.T.converge_clause_sec
                    if _tailref and _tailref[-1] in '，,、：:—…' else self.T.converge_tail_sec)
        live_stable = pending == getattr(self, '_pend_live_prev', '')
        self._pend_live_prev = pending
        ok_age = time.time() - getattr(self, '_pend_ok_ts', time.time())
        converged = (pend_ok and ok_age >= need_sec
                     and (live_stable or ok_age >= self.T.converge_force_sec))
        silence_flush = (time.time() - self._last_loud > self._sil_flush_sec() and pending
                         and time.time() - self._pend_ts > self.T.pending_settle_sec)
        # 12s 强制：识别之后再取实时长度判定——识别+等锁可占 1-2s，拍首采的长度到
        # 做决定时已经过期，缓冲会一路顶到上限开始滑动（假设起点漂移）。
        # 注意 >= 而非 >：缓冲上限恰好等于阈值时，严格大于永不为真
        # （曾致连续语流卡死14秒窗口、两拍永不一致、句子永不产生）
        utt_full = self._utt_len() >= SR*self.T.force_flush_sec
        if converged or silence_flush or utt_full:
            # 收割一切未发文本（活文本整段，含未一致尾巴，一句不丢）。
            # 碎渣免疫：收段在词中切刀会掉出' m.'式单音节渣——音频仍在
            # reset_tail 尾巴里，下一句会完整带上，直接丢（<2个非标点字符）
            frags = machine.flush_all()
            if frags:
                # 停顿采样：收段且说话人确已停顿 → 开始量这次停顿（全长要等再次
                # 有声，见 PauseSampler）；说话中强断时 arm 自行忽略
                self._pauses.arm(time.time(), self._last_loud)
            for frag in frags:
                if not frag or len(frag.strip('。，,、！!？?…—；;: .')) < 2:
                    continue
                # 跟译已按照整段发往当前槽，不能再按逗号拆成两个槽，
                # 否则第一半原文会挂上整句的译文，后一半还会重复出现。
                self._emit(frag)
            self._drop_pending_slot()   # 待发槽里的流式残句已随收割作废
            self._reopen_window()
            self._pend_show = ''
            self._pend_ok_show = ''
            self._pend_ok_prev = ''
            self._pend_live_prev = ''
            self._pend_ok_ts = time.time()
        elif (not pending and self._last_loud > 0
              and time.time() - self._last_loud >= self._sil_flush_sec()
              and self._utt_len() > int(SR*self.T.min_utt_sec)):
            # 停顿收尾：待发文本已空且停顿达到静音阈值 → 缓冲里只剩已发出的内容和
            # 静音，裁掉重新开窗。不裁的话强制断句按缓冲墙钟计时，会把停顿和已发出
            # 的句子都算进去——停顿后的下一句刚开口就被砍（实测 7s 停顿后下一句说了
            # 3.2s 就被强制在逗号处切开）。静音期间缓冲攒到 min_utt（识别本来就要
            # 开始跑的长度）才裁一次，不必每拍都裁
            machine.reset()
            self._reopen_window()
            self._pend_ok_prev = ''
            self._pend_live_prev = ''

    # ─── 整句翻译，必要时由大模型精修 ───
    def _mt_worker(self):
        while True:
            item = self.sent_q.get()
            text, sseq = item[:2]
            gen, target = item[2:] if len(item) > 2 else (self._gen, self.args.to)
            if self.mt is None or gen != self._gen or target != self.args.to:
                continue
            # 同一个模型、同一段文字尚在跟译时，等待结果而非再生成一次。
            inflight = self._inflight
            if inflight and self.mt_fast is self.mt:
                (g, seq, _, lang, src), done = inflight
                if (g, seq, lang) == (gen, sseq, target) and self._same_source(src, text):
                    done.wait()
            if gen != self._gen or target != self.args.to:
                continue
            t0 = time.time()
            zh = None
            try:
                if self.args.to == 'Chinese' and is_mostly_cjk(text):
                    zh = text
                else:
                    zh = self._reuse_translation(self._fast_done.get(sseq), text)
                if not zh:
                    # 短暂让等待 GPU 的识别和跟译优先执行。
                    waited = 0.0
                    while self._stream_waiting > 0 and waited < 0.2:
                        time.sleep(0.05)
                        waited += 0.05
                    # 过载降档：积压>2 精修用快层清账
                    mt_use = self.mt
                    if (self.sent_q.qsize() > 2 and self.mt_fast is not None
                            and self.mt_fast is not self.mt):
                        mt_use = self.mt_fast
                        print(f'[mt-shed] 积压{self.sent_q.qsize()}，精修降档2B', flush=True)
                    with self._gpu_lock:
                        if mt_use is None or gen != self._gen or target != self.args.to:
                            continue
                        mt_use.target = self.args.to
                        cached = self._fast_done.get(sseq)
                        # A confirmation already running when the final arrived
                        # may have completed while we waited for the lock.
                        if mt_use is self.mt:
                            zh = self._reuse_translation(cached, text)
                        # A late period alone must not change the translation.
                        # Validate a provisional result with the same complete
                        # words, using serial decoding without any draft bias.
                        if (not zh and mt_use is self.mt and isinstance(cached, _PreviewOnly)
                                and not cached.rejected and not cached.confirmed
                                and cached[0] != text and self._same_source(cached[0], text)):
                            original = cached[0]
                            zh = self._reuse_translation((original, self._translate(mt_use, original, sseq)), text)
                        if not zh:
                            zh = self._translate(mt_use, text, sseq)
            except Exception as e:
                print(f'[mt] 出错: {type(e).__name__}', flush=True)
                zh = None
            if gen != self._gen or target != self.args.to:
                continue
            if not zh:
                # 二线：快层重试一次
                try:
                    if self.mt_fast is not None and self.mt_fast is not self.mt:
                        with self._gpu_lock:
                            self.mt_fast.target = self.args.to
                            zh = self._translate(self.mt_fast, text, sseq)
                except Exception as e:
                    print(f'[mt-retry] 失败: {e}', flush=True)
                    zh = None
            if not zh:
                # 三线：原文顶上——绝不留空行（军令：每句中文可见）
                zh = '⚠ ' + text
                print(f'[mt-fallback] 无法翻译 seq={sseq}', flush=True)
            with self._session:
                if gen != self._gen or target != self.args.to:
                    continue
                if not getattr(self.args, 'menubar', False):
                    print(f'[mt  {time.time()-t0:.1f}s] {zh}', flush=True)
                if self.logf:
                    try:
                        self.logf.write(f'{time.strftime("%H:%M:%S")}\t{text}\t{zh}\n')
                        self.logf.flush()
                    except Exception:
                        pass
                # 译文统一在 t 位（英文在 o 位）——显示层 slots.feed 按这个约定取 zh_final。
                # 曾错放在 o 位：显示层永远读到空串，精修从未上屏、无跟译的句子卡满 15s 保险丝
                self.ui_q.put(('fzh', '', zh, sseq))
                failed = zh.startswith('⚠ ')
                if failed != self._warned:
                    self._warned = failed
                    if self.on_translation_error:
                        self.on_translation_error(failed)

    def change_target(self, language):
        """不重开音频或重置句号。旧语言的结果不能覆盖切换后的字幕。"""
        with self._session:
            preview = self._preview_source
            self.args.to = language
            self._latest = self._inflight = None
            self._fast_done.clear()
            self._prior_clause.clear()
            self._mt_committed = ''
            self._preview_source = None
            self._pend_gen += 1
            for seq, text in list(self._recent.items()):
                self.sent_q.put((text, seq, self._gen, language))
            # The recognizer may be paused. Re-tag the live slot now so it
            # accepts the new language without waiting for a source change.
            if (self.running and preview and preview[:3] ==
                    (self._gen, self._sseq + 1, self._pend_gen - 1)):
                self.ui_q.put(('pen', preview[-1], self._pend_gen, self._sseq + 1))
                self._follow(preview[-1])

    def switch_asr(self, spec):
        """Stop the previous session before changing the recognition model."""
        was = self.running
        if was:
            self.stop()
        if isinstance(self.asr, Parakeet):
            self.asr.close()
        with self._gpu_lock:
            self.asr = None
            self.args.asr = spec
        save_config(dict(load_config(), asr=spec))
        return was

    # ─── 菜单切换翻译方式 ───
    def switch_way(self, mt):
        mt = canonical_mt(mt)
        was = self.running
        if was:
            self.stop()
        if self.mt is not None:
            with self._gpu_lock:   # 等在飞 generate 结束再拆（并发清缓存=野内存）
                self.mt = None
                self.mt_fast = None
            gc.collect()
            try:
                import mlx.core as mx
                mx.clear_cache()
            except Exception:
                pass
        self.args.mt = mt
        save_config(dict(load_config(), mt=mt))
        return was
