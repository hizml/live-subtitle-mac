"""Replay fixed, masked 0.11.4 messages through the real movie subtitle renderer.

Only the presentation stage runs here. No YouTube access, audio, models,
wall-clock timing or AppKit. See fixtures/youtube/README.md for the protocol.
"""
from collections import defaultdict
from difflib import SequenceMatcher
import json
from math import ceil
from pathlib import Path
import re
from statistics import median
from string import ascii_letters
from types import SimpleNamespace

import pytest

from livesub import slots

FIXTURES = Path(__file__).parent / 'fixtures' / 'youtube'
TICK_MS = 40
# One synthetic Han character per opaque symbol, preserving length and equality.
HAN = str.maketrans({c: chr(0x5100 + i) for i, c in enumerate(ascii_letters)})


def replay(events, monkeypatch):
    """Feed events before the next virtual UI tick and save visible changes."""
    now = 0
    monkeypatch.setattr(slots, 'time', SimpleNamespace(time=lambda: now / 1000))
    display = slots.DisplaySlots()
    frames = defaultdict(list)
    i = 0
    for now in range(0, events[-1][0] + 2000, TICK_MS):
        while i < len(events) and events[i][0] <= now:
            _, kind, source, translation, seq = events[i]
            display.feed(kind, seq, source, translation)
            i += 1
        display.advance(movie=True)
        text = display.lines()['cz']
        if display.disp in frames:
            assert text, f'visible line {display.disp} disappeared before the next one'
        if text:
            row = frames[display.disp]
            if not row or text != row[-1][1]:
                row.append((now, text))
    assert i == len(events)
    return frames


def revisions(rows, long_ids):
    """Count non-append changes. An interior edit starts before the last 3 chars."""
    count = interior = removed = 0
    for seq, frames in rows.items():
        text = [re.sub(r'\W', '', zh) for _, zh in frames]
        for old, new in zip(text, text[1:]):
            if new.startswith(old):
                continue
            count += 1
            if seq in long_ids:
                interior += len(old) >= 6 and not new.startswith(old[:-3])
                blocks = SequenceMatcher(None, old, new, autojunk=False).get_matching_blocks()
                removed += len(old) - sum(block.size for block in blocks)
    return count, interior, removed


def metrics(events, markers, frames):
    sources = {}
    english = set()
    finals = {}
    long_ids = set()
    for at, kind, source, translation, seq in events:
        if kind in ('pen', 'fen'):
            sources.setdefault(seq, at)
        if kind == 'fen':
            assert seq not in english
            english.add(seq)
            if len(source.split()) >= 15:
                long_ids.add(seq)
        if kind == 'fzh':
            assert seq not in finals
            finals[seq] = at, translation
    assert list(frames) == list(finals) == list(sources) == sorted(english)
    onset, final_wait, first_word = [], [], []
    for seq, (at, expected) in finals.items():
        row = frames[seq]
        assert row[-1][1] == expected, f'final dropped or overwritten at {seq}'
        onset.append(row[0][0] - sources[seq])
        # A matching preview can be visible before the final is queued.
        final_wait.append(max(0, row[-1][0] - at))
    for seq, start_ms, alternatives in markers:
        matches = [at for at, zh in frames[seq] if any(token in zh for token in alternatives)]
        assert matches, f'missing marker at {start_ms}'
        first_word.append(matches[0] - start_ms)
    return dict(n=len(finals), long=len(long_ids), changes=revisions(frames, long_ids),
                onset=onset, final_wait=final_wait, words=first_word)


def load(name):
    data = json.loads((FIXTURES / f'{name}.json').read_text(encoding='utf-8'))
    assert data['version'] == '0.11.4'
    for event in data['events']:
        if event[1] in ('pzh', 'fzh'):
            event[3] = event[3].translate(HAN)
    markers = [(s, t, [a.translate(HAN) for a in alts]) for s, t, alts in data['markers']]
    return data['events'], markers


@pytest.fixture(scope='module')
def clips():
    results = {}
    for name in ('time', 'paper', 'stress'):
        events, markers = load(name)
        with pytest.MonkeyPatch.context() as patch:
            frames = replay(events, patch)
        results[name] = metrics(events, markers, frames)
    return results


@pytest.mark.parametrize('name, sentences, long_count, markers, changes, interior, removed', [
    ('time',   12, 5, 6, 63, 26, 106),
    ('paper',  15, 5, 7, 64, 19, 80),
    ('stress', 14, 2, 8, 38, 10, 44),
])
def test_movie_rewrites_and_finals(clips, name, sentences, long_count, markers,
                                   changes, interior, removed):
    result = clips[name]
    assert (result['n'], result['long'], len(result['words'])) == (sentences, long_count, markers)
    assert max(result['final_wait']) <= TICK_MS
    all_changes, middle_changes, long_removed = result['changes']
    assert all_changes <= changes
    assert middle_changes <= interior
    assert long_removed <= removed


@pytest.mark.parametrize('key, p50, p90, worst', [
    ('onset', 138, 606, 966),     # First source message to first Chinese paint.
    ('words', 939, 1272, 2444),   # English word onset to corresponding Chinese marker.
])
def test_movie_visibility_budget(clips, key, p50, p90, worst):
    # Withholding previews may reduce revisions but must not defeat low latency.
    delays = sorted(ms for clip in clips.values() for ms in clip[key])
    assert delays[0] >= 0
    assert median(delays) <= p50 + TICK_MS
    assert delays[ceil(.9 * len(delays)) - 1] <= p90 + TICK_MS
    assert delays[-1] <= worst + TICK_MS


def test_quick_rewrites_do_not_increase(monkeypatch):
    """Same 0.11.4 events, measuring readability at a 40 ms display tick."""
    rapid = 0
    for name in ('time', 'paper', 'stress'):
        events, _ = load(name)
        for frames in replay(events, monkeypatch).values():
            for (start, old), (end, new) in zip(frames, frames[1:]):
                if end - start < 350 and not re.sub(r'\W', '', new).startswith(re.sub(r'\W', '', old)):
                    rapid += 1
    assert rapid <= 72
