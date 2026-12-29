"""Replay synthesized speech at wall-clock speed through ASR, MT and DisplaySlots.
Uses only synthetic audio and local inference. Requires cached ASR and translation models.
"""
import argparse
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["HF_HUB_OFFLINE"] = "1"
from livesub import pipeline
from livesub.slots import DisplaySlots
from livesub.models import DEFAULT_MT, DEFAULT_ASR, COREML_ASRS, UNIFIED_ASR, STANDARD_ASR, resolve_model

# Distinct keywords near the ends of short utterances. Include a longer continuous turn.
SCRIPT = [
    ("Take the train to London.", "伦敦"),
    ("Bring your passport.", "护照"),
    ("Our flight leaves tomorrow.", "明天|明日"),
    ("The hotel is near the airport.", "机场"),
    ("Can you call a taxi?", "出租|打车|计程车"),
    ("I left my phone in the kitchen.", "厨房"),
    ("Please close the window.", "窗"),
    ("It's going to rain.", "雨"),
    ("We should wait until the traffic clears and then take the old road across the river to the museum.", "博物馆"),
    ("The children are playing football.", "足球|踢球"),
    ("We need more water.", "水"),
    ("My sister works at a hospital.", "医院"),
    ("I just bought a red bicycle.", "自行车|单车"),
    ("Thank you for your help.", "谢"),
]
SR = pipeline.SR


def fixture(folder):
    folder.mkdir(parents=True, exist_ok=True)
    chunks, ends = [], []
    for i, (text, _) in enumerate(SCRIPT):
        file = folder / f'line-{i}.aiff'
        if not file.exists() or file.stat().st_size <= 4096:
            subprocess.run(['say', '-r', '235', '-v', 'Samantha', '-o', file, text], check=True)
        raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', file, '-ar', str(SR), '-ac', '1', '-f', 's16le', '-'])
        pcm = np.frombuffer(raw, dtype=np.int16)
        idx = np.flatnonzero(abs(pcm) > 300)
        chunks.append(pcm[:idx[-1] + 1])
        ends.append(sum(map(len, chunks)) / SR)
        chunks.append(np.zeros(round(SR * 0.10), np.int16))
    return np.concatenate(chunks + [np.zeros(SR * 5, np.int16)]), ends


def run(folder, outfile, mt=DEFAULT_MT, asr=DEFAULT_ASR):
    audio, ends = fixture(folder)
    pipeline.load_config = lambda: {}
    q = queue.Queue()
    args = SimpleNamespace(asr=asr, mt=mt, to="Chinese", log=None)
    p = pipeline.Pipeline(args, q)
    path = resolve_model(asr)
    if not path:
        raise RuntimeError(f'Missing cached recognition model: {asr}')
    if asr in COREML_ASRS:
        p.asr = pipeline.Parakeet(path, unified=asr == UNIFIED_ASR)
    else:
        p.asr = pipeline.ASR(path)
        p.asr(audio[:SR].astype(np.float32) / 32768.)
    p.mt = p._build_mt()
    p.mt_fast = p._build_fast_mt()
    p.mt('Good morning.')
    p._reset_session_state()
    seen, events, frames = {}, [], []
    slots = DisplaySlots()
    start = time.monotonic()
    elapsed = lambda: time.monotonic() - start
    p.running = True
    for f in (p._mt_worker, p._partial_worker):
        threading.Thread(target=f, daemon=True).start()
    n = next_poll = 0
    while n < len(audio):
        t = elapsed()
        end = min(len(audio), int(t * SR))
        if end - n >= 320 or end == len(audio):
            pcm = audio[n:end]
            with p._live_lock:
                p._utt = np.concatenate((p._utt, pcm))[-int(SR * p.T.utt_cap_sec):]
                p._since_asr += len(pcm)
                if np.sqrt(np.mean((pcm.astype(np.float32) / 32768.)**2)) > p.T.rms_loud:
                    p._last_loud = time.time()
            n = end
        if t >= next_poll:
            next_poll += 0.07
            while not q.empty():
                kind, o, tr, seq = q.get_nowait()
                events.append([round(t, 3), kind, o, tr, seq])
                slots.feed(kind, seq, o, tr)
            slots.advance(movie=True)
            ln = slots.lines()
            if not frames or frames[-1][1] != ln:
                frames.append([round(t, 3), ln])
            for i, (en, pattern) in enumerate(SCRIPT):
                if i not in seen and re.search(pattern, ln["cz"]):
                    seen[i] = round(t - ends[i], 3)
        time.sleep(.004)
    p.running = False
    if asr in COREML_ASRS:
        p.asr.close()
    summary = dict(asr=asr, mt=mt, hits=len(seen), total=len(ends), seconds=round(ends[-1], 3),
                   median=round(float(np.median(list(seen.values()))), 3) if seen else None,
                   p90=round(float(np.percentile(list(seen.values()), 90)), 3) if seen else None,
                   delays={en: seen.get(i) for i, (en, _) in enumerate(SCRIPT)})
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    outfile.write_text(json.dumps(dict(summary=summary, ends=ends, frames=frames, events=events), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('folder', type=Path)
    ap.add_argument('outfile', type=Path)
    ap.add_argument('--mt', default=DEFAULT_MT, choices=['2B', 'Hy-MT3'])
    ap.add_argument('--asr', default=DEFAULT_ASR, choices=[STANDARD_ASR, *COREML_ASRS])
    a = ap.parse_args()
    run(a.folder, a.outfile, a.mt, a.asr)
