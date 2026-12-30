"""Core ML streaming ASR. Only acoustic features go to the local Swift helper."""
import json
import os
import time
import re
from pathlib import Path
import select
import subprocess
import threading

import numpy as np

from .boundary import is_internal_period
from .clause import choose_break, expects_complement, pause_ready
from .sentence import SentenceMachine


def helper_path():
    root = Path(__file__).resolve().parents[1]
    if root.parent.name == 'Resources' and root.parents[1].name == 'Contents':
        return root.parents[1] / 'Helpers' / 'parakeet'
    return root / 'parakeet'


def _filters():
    # Slaney scale, 128 triangular filters normalized to equal area.
    step = np.log(6.4) / 27
    mel = np.linspace(0, 15 + np.log(8) / step, 130)
    hz = np.where(mel < 15, mel * (200 / 3), 1000 * np.exp((mel - 15) * step))
    left, mid, right = (x[:, None] for x in (hz[:-2], hz[1:-1], hz[2:]))
    freq = np.fft.rfftfreq(512, 1 / 16000)
    heights = np.minimum((freq-left)/(mid-left), (right-freq)/(right-mid))
    return (np.maximum(0, heights) * 2 / (right-left)).astype(np.float32)


_MEL = _filters()
_WINDOW = np.hanning(400).astype(np.float32)


def _mel(x):
    signal = x.astype(np.float32) / 32768
    signal[1:] -= .97 * signal[:-1]
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(signal, 200), 400)[::160]
    power = np.abs(np.fft.rfft(frames * _WINDOW, n=512, axis=1)) ** 2
    return np.log(_MEL @ power.T + 2**-24).astype('<f4')


def features(x):
    return _mel(x).tobytes()


# Unified 70/2/2 uses 70 past, two current and two future 80 ms frames.
_WINDOW_SAMPLES = 74 * 1280


def unified_features(x):
    # Only valid frames count towards NeMo's per-bin normalization. The
    # extra frame from centered STFT and the rest of the window stay zero.
    valid = _mel(x)[:, :len(x) // 160]
    packet = np.zeros((128, _WINDOW_SAMPLES // 160 + 1), dtype='<f4')
    centered = valid - valid.mean(axis=1, keepdims=True, dtype=np.float64)
    packet[:, :valid.shape[1]] = centered / (centered.std(axis=1, ddof=1, keepdims=True) + 1e-5)
    return packet.tobytes()


class StreamAudio:
    """Segment 16 kHz mono PCM by sample count, independent of pipe reads."""

    FRAME = 320   # 20 ms
    PREROLL = 8 * FRAME

    def __init__(self, threshold, gate_sec):
        self.power = (threshold * 32768) ** 2
        self.limit = int(max(2., gate_sec) * 16000)
        self.quiet = None
        self._tail = np.empty(0, np.int16)
        self._pending = self._tail

    def feed(self, pcm):
        # In particular, a quiet onset immediately before a loud vowel must
        # survive even if the preceding read was entirely below threshold.
        data = np.concatenate((self._pending, pcm))
        end = len(data) - len(data) % self.FRAME
        self._pending = data[end:].copy()
        if not end:
            return data[:0]
        frames = data[:end].reshape(-1, self.FRAME)
        loud = np.mean(frames.astype(np.float32) ** 2, axis=1) > self.power
        keep = []
        for active, frame in zip(loud, frames):
            if active:
                if self._tail.size:
                    keep.append(self._tail)
                    self._tail = self._tail[:0]
                self.quiet = 0
            elif self.quiet is not None:
                self.quiet += self.FRAME
            if self.quiet is not None and self.quiet <= self.limit:
                keep.append(frame)
            else:
                self._tail = np.concatenate((self._tail, frame))[-self.PREROLL:]
        return np.concatenate(keep) if keep else data[:0]


class Parakeet:
    unified = False

    def __init__(self, folder, *, cpu=False, unified=False):
        self.unified = unified
        self._history = 0
        self._blank_hops = None
        path = Path(folder) if unified else Path(folder) / '160ms'
        self.vocab = json.loads((path / 'vocab.json').read_text())
        self._lock = threading.Lock()
        self.timing = None
        self.buf = np.empty(0, np.int16)
        cmd = [str(helper_path()), str(path)]
        if unified:
            cmd.append('--unified')
        if cpu:
            cmd.append('--cpu')
        if not helper_path().is_file():
            raise RuntimeError('缺少 Parakeet 识别助手，请重新安装或按 README 编译。')
        self.child = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            os.set_blocking(self.child.stdin.fileno(), False)
            if self._exchange(b'', 90) != b'ready':
                raise RuntimeError('识别助手未就绪')
        except BaseException:
            self.close()
            raise

    def _exchange(self, data, timeout=5):
        p = self.child
        # Unified packets exceed the pipe buffer. A stuck child must time
        # out while writing too, so stop/switch can always acquire the lock.
        deadline = time.monotonic() + timeout
        remaining = memoryview(data)
        while remaining:
            if not select.select([], [p.stdin], [], max(0., deadline - time.monotonic()))[1]:
                raise TimeoutError('Core ML 识别助手写入超时')
            remaining = remaining[os.write(p.stdin.fileno(), remaining):]
        if not select.select([p.stdout], [], [], max(0., deadline - time.monotonic()))[0]:
            raise TimeoutError('Core ML 识别助手超时')
        line = p.stdout.readline(256)
        if not line.endswith(b'\n'):
            raise RuntimeError('Core ML 识别助手已退出')
        return line.strip()

    def close(self):
        with self._lock:
            p = self.child
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(.5)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
            p.stdin.close()
            p.stdout.close()

    def reset(self):
        with self._lock:
            self.buf = np.empty(0, np.int16)
            self._history = 0
            self._blank_hops = None
            if self._exchange(b'R') != b'ok':
                raise RuntimeError('Core ML 状态复位失败')

    def _restart_after_gap(self, emitted, samples, end):
        """Reset a stale Unified decoder once at a quiet point after speech.

        Applause can keep the input gate open much longer than a pause.
        The predictor can then skip the next onset. Count decoded audio,
        independent of pipe read size, wall time and translation speed.
        """
        if emitted:
            self._blank_hops = 0
            return False
        if self._blank_hops is None:
            return False
        self._blank_hops += 1
        if self._blank_hops < 18:  # 2.88 s without a token
            return False
        recent = samples[end-3*2560:end].astype(np.float32)  # last 480 ms
        if np.mean(recent * recent) >= (32768 * .008) ** 2:
            return False
        if self._exchange(b'R') != b'ok':
            raise RuntimeError('Core ML 状态复位失败')
        self._blank_hops = None
        return True

    def feed(self, pcm):
        with self._lock:
            samples = np.concatenate((self.buf, pcm))
            offset = self._history if self.unified else 0
            tokens = []
            while len(samples) - offset >= 2560:
                if self.unified:
                    # The first pass needs a full 320 ms. Subsequent passes
                    # advance 160 ms, keeping a bounded raw context window.
                    end_sample = offset + (2560 if offset else 5120)
                    if end_sample > len(samples):
                        break
                    packet = unified_features(samples[max(0, end_sample-_WINDOW_SAMPLES):end_sample])
                    offset = end_sample
                else:
                    packet = features(samples[offset:offset+2560])
                    offset += 1280
                start, end, *ids = self._exchange(b'F' + packet).split()
                if self.timing is not None:
                    self.timing(int(start)/1e9, int(end)/1e9)
                before = len(tokens)
                for token in ids:
                    if not self.unified and token == b'1024':
                        if self._exchange(b'R') != b'ok':
                            raise RuntimeError('Core ML 状态复位失败')
                        tokens.append(None)
                    elif 0 < int(token) < 1024:
                        tokens.append(self.vocab[token.decode()])
                if self.unified and self._restart_after_gap(len(tokens) > before, samples, offset):
                    # The last 160 ms are lookahead, still to be decoded.
                    # Retain that hop and any subsequent unused samples.
                    samples = samples[offset-2560:]
                    offset = 0
            if self.unified:
                self._history = min(offset, _WINDOW_SAMPLES - 2560)
                offset -= self._history
            self.buf = samples[offset:].copy()
            return tokens


_TIME_PHRASE = re.compile(
    r"\b(?:a|an|each|every|this|last|next|past|first|second|third|fourth|fifth|"
    r"one|two|three|four|five|six|seven|eight|nine|ten|\d+) "
    r"(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?)$", re.I)


def completes_time_phrase(text):
    """Only a hint for tentative translations, never an ASR boundary."""
    return bool(_TIME_PHRASE.search(text))


class StreamingText:
    """Accumulate SentencePiece fragments. An acoustic endpoint can occur mid-clause."""
    _join = {'a','an','the','to','of','from','for','with','and','in','on','by','as',
             'or','but','my','your','our','their','at','that','what','if','is','are','have'}

    def __init__(self):
        self.text = ''
        self.updated = 0.
        self.endpoint = False
        self._restart = ''
        self._restart_until = 0.
        self._began = 0.
        self._after_boundary = False
        self._whole_piece = False
        self._noun_suffix = False
        self._paused = False
        self._echo = ''

    @staticmethod
    def _opener(text):
        # A short introductory phrase can be followed by a rhetorical pause.
        # Show it now, but keep the context for the main clause.
        words = text.casefold().rstrip(',').split()
        if words and words[0] in {'so', 'and', 'but', 'well', 'now'}:
            words = words[1:]
        return (2 <= len(words) <= 5 and words[0] in {
            'in', 'on', 'at', 'during', 'after', 'before', 'from', 'with', 'for', 'by',
        } and not any(w in {'i', 'we', 'they', 'he', 'she', 'you', 'it', 'is', 'was', 'were'}
                      for w in words[1:]))

    def _short_burst(self, now, window=.36):
        # A period arriving late must not erase a pause or re-open a real sentence.
        return not self._paused and now - self._began <= window and now - self.updated < .24

    def _possible_echo(self, now):
        # A two-word subject + verb that arrived in a single packet can
        # be a false start. Keep it revisable through one short breath.
        # This is only a commit delay: the normal preview still runs.
        return (not self.endpoint and not self._after_boundary
                and self._began == self.updated and now - self.updated < .42
                and re.fullmatch(r"(?i)(?:i|you|he|she|we|they|it) [a-z]+\.", self.text.strip()))

    def _resolve_restart(self, done, expired=False):
        if not self._restart:
            return
        # The recognizer can insert a period and re-emit a short prefix in
        # the very next packet. Only discard the first copy once we see the
        # same complete words AND an extension. Preserve repeated sentences.
        first = self._restart[:-1].casefold()
        second = self.text.strip().casefold()
        if not expired and (first.startswith(second) or second == first + ','):
            return
        extension = second.removeprefix(first + ' ')
        if extension == second:
            extension = second.removeprefix(first + ', ')
        if not expired and extension != second and extension[0].isalnum():
            # Keep explicit reversals, including a negation split across packets.
            if extension in {'n', 'no', 'ne', 'nev', 'neve', 'b', 'bu'}:
                return
            if not re.match(r'(not|never|no|but)\b', extension):
                self._echo = first
                self._restart = ''
                return
        done.append(self._format(self._restart))
        self._restart = ''

    @staticmethod
    def _format(text):
        text = re.sub(r"\bi\b", "I", text.strip())
        return text[:1].upper() + text[1:]

    @staticmethod
    def _end(text, following=''):
        if not text.endswith(('.', '?', '!', ';')):
            return False
        if not text.endswith('.'):
            return True
        # The same abbreviation/initial rules as the batch recognizer.
        view = SentenceMachine._view_of(text)
        if following:
            n = len(view['tokens'])
            view = SentenceMachine._view_of(text + ' ' + following)
        else:
            n = len(view['tokens'])
        return bool(n and not is_internal_period(view, n, partial=True))

    def push(self, tokens, now, silence):
        done = []

        def flush(keep=''):
            if any(c.isalnum() for c in self.text):
                done.append(self._format(self.text))
            self.text = keep
            self._echo = ''
            self.endpoint = False

        self._paused |= silence >= .24
        self._resolve_restart(done, now >= self._restart_until or silence >= .4)
        for piece in tokens:
            if piece is None:
                self._resolve_restart(done, True)
                self.endpoint = True
                continue
            # A period can arrive after the silence timeout already closed its sentence.
            if not self.text.strip() and piece.strip('▁') in {'.', ',', ';', ':', '?', '!'}:
                continue
            if piece.startswith('▁'):
                words = self.text.split()
                if words:
                    tail = words[-1].lower().rstrip('.,')
                    if ((self.endpoint and tail not in self._join and not expects_complement(tail))
                            or self._end(self.text.rstrip(), piece[1:])):
                        text = self.text.strip()
                        if (not self.endpoint and text.endswith('.') and 2 <= len(words) <= 4
                                and (self._short_burst(now, window=.44) or self._possible_echo(now))
                                and text.casefold().startswith(piece[1:].casefold())):
                            self._restart = text
                            self._restart_until = now + .52
                            self.text = ''
                        else:
                            flush()
                    elif len(words) >= 8:
                        # Use only completed words, including the right-hand
                        # evidence. Never treat "but" in "butter" as a break.
                        if (words[-1].endswith(',') and tail not in self._join and len(words) >= 11
                                and piece[1:2].islower()):
                            flush()
                        else:
                            cut = choose_break(words)
                            if cut:
                                self.text = ' '.join(words[:cut])
                                flush(' '.join(words[cut:]))
                self.endpoint = False
            if not self.text.strip():
                self._began = now
                self._after_boundary = bool(done or self._restart)
                self._paused = silence >= .24
            self._whole_piece = piece.startswith('▁') and piece[1:].isalpha()
            # An isolated suffix is stronger evidence than the same last
            # letters in a split stem (e.g. se + vent + h).
            self._noun_suffix = piece == 'ent'
            self.text += piece.replace('▁', ' ')
            self.updated = now
            self._resolve_restart(done)

        if self._restart:
            return done, ''
        age = now - self.updated
        current = self.text.strip()
        if not current:
            return done, ''
        tail = current.split()[-1].lower().rstrip('.,')
        # A short burst can still be a restarted prefix. Preserve its
        # original window and never infer a full stop after a digit.
        punctuated = (age >= .12 and not self._possible_echo(now)
                      and self._end(current) and not re.search(r'\d\.$', current)
                      and (age >= .24 or not current.endswith('.') or len(current.split()) >= 5))
        if ((self.endpoint and tail not in self._join and not expects_complement(tail))
                or punctuated or age >= 2.6
                or ((age > 1.75 or pause_ready(current, age, silence))
                    and not self._opener(current))):
            flush()
            return done, ''
        # A short burst can end in a stand-alone period one packet before
        # the recognizer restarts. Do not let that draft reach MT first.
        if (current.endswith('.') and 2 <= len(current.split()) <= 3
                and self._short_burst(now)
                and re.match(r"(?i)^(i|you|we|he|she|it|they|that|this|there)\b", current)):
            return done, ''
        if self._possible_echo(now):
            current = current[:-1]  # a later continuation can still remove the stop
        # Punctuation also closes a word. Keep incomplete subwords out of MT.
        # A long vocabulary word emitted in one piece is a better preview
        # candidate than an unfinished suffix. Do not shorten the restart
        # window or change any sentence boundary / committed transcript.
        wait = .19
        if len(current.split()) >= 3 and tail not in self._join and not self._echo:
            if self._whole_piece and len(tail) >= 4:
                wait = .055
            elif completes_time_phrase(current):
                wait = .08
            elif self._noun_suffix and len(tail) >= 5 and tail.isalpha():
                wait = .09
            elif (len(tail) >= 6 and tail.isalpha()
                  and tail.endswith(('tion', 'sion', 'ness', 'ment', 'ist', 'ly', 'able', 'ate'))):
                wait = .09
        if age < wait and not self.text.endswith((' ', '.', ',', '?', '!', ';', ':')):
            current = current.rpartition(' ')[0]
        # After a restart the next word is still incomplete. Never submit
        # just the abandoned prefix to translation while that word grows.
        if self._echo and current.casefold() == self._echo:
            return done, ''
        if len(current.split()) < 2 and age < .35:
            current = ''
        return done, self._format(current)
