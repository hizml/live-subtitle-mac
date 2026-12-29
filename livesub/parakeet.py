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
from .clause import choose_break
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


class Parakeet:
    unified = False

    def __init__(self, folder, *, cpu=False, unified=False):
        self.unified = unified
        self._history = 0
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
            if self._exchange(b'R') != b'ok':
                raise RuntimeError('Core ML 状态复位失败')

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
                for token in ids:
                    if not self.unified and token == b'1024':
                        if self._exchange(b'R') != b'ok':
                            raise RuntimeError('Core ML 状态复位失败')
                        tokens.append(None)
                    elif 0 < int(token) < 1024:
                        tokens.append(self.vocab[token.decode()])
            if self.unified:
                self._history = min(offset, _WINDOW_SAMPLES - 2560)
                offset -= self._history
            self.buf = samples[offset:].copy()
            return tokens


class StreamingText:
    """Accumulate SentencePiece fragments. An acoustic endpoint can occur mid-clause."""
    _join = {'a','an','the','to','of','from','for','with','and','in','on','by','as',
             'or','but','my','your','our','their','at','that','what','if','is','are','have'}

    def __init__(self):
        self.text = ''
        self.updated = 0.
        self.endpoint = False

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
            self.endpoint = False

        for piece in tokens:
            if piece is None:
                self.endpoint = True
                continue
            # A period can arrive after the silence timeout already closed its sentence.
            if not self.text.strip() and piece.strip('▁') in {'.', ',', ';', '?', '!'}:
                continue
            if piece.startswith('▁'):
                words = self.text.split()
                if words:
                    tail = words[-1].lower().rstrip('.,')
                    if ((self.endpoint and tail not in self._join)
                            or self._end(self.text.rstrip(), piece[1:])):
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
            self.text += piece.replace('▁', ' ')
            self.updated = now

        age = now - self.updated
        current = self.text.strip()
        if not current:
            return done, ''
        tail = current.split()[-1].lower().rstrip('.,')
        if ((self.endpoint and tail not in self._join)
                or (age >= .24 and self._end(current) and not re.search(r'\d\.$', current))
                or (silence >= .85 and age >= .45 and tail not in self._join)
                or age > 1.75):
            flush()
            return done, ''
        # Punctuation also closes a word. Keep incomplete subwords out of MT.
        if age < .19 and not self.text.endswith((' ', '.', ',', '?', '!', ';', ':')):
            current = current.rpartition(' ')[0]
        if len(current.split()) < 2 and age < .35:
            current = ''
        return done, self._format(current)
