"""Bounded right-context checks for Unified's punctuation and short restarts."""
import pytest

from livesub.parakeet import StreamingText


@pytest.mark.parametrize('batches,expected', [
    ([['▁I','▁le','ft'], ['.', '▁I','▁le','ft'], ['▁my'], ['▁phone','.']],
     'I left my phone.'),
    ([['▁It',"'",'s','▁go','ing'], ['.', '▁It',"'",'s'], ['▁go','ing'],
      ['▁to'], ['▁rain','.']], "It's going to rain."),
    ([['▁We', '▁went', '.', '▁W'], ['e','▁w'], ['ent','▁home','.']], 'We went home.'),
])
def test_streaming_restart_before_commit_and_translation(batches, expected):
    stream = StreamingText()
    emitted, previews = [], []
    for i, pieces in enumerate(batches):
        now = i * .16
        for step in range(4):
            done, preview = stream.push(pieces if not step else [], now + step * .04, 0)
            emitted += done
            if preview:
                previews.append(preview)
    assert all(expected.startswith(t) and len(t.split()) > 2 for t in previews)
    assert previews and previews[-1] == expected
    assert emitted + stream.push([], now + .3, .27)[0] == [expected]


@pytest.mark.parametrize('line,expected', [
    ('We went. We stayed.', ['We went.', 'We stayed.']),
    ('We went. We went.', ['We went.', 'We went.']),
    ('Go! Go! Go!', ['Go!', 'Go!', 'Go!']),
    ('We win. We winter here.', ['We win.', 'We winter here.']),
    ('Did we? Did we lose?', ['Did we?', 'Did we lose?']),
    ('Go. Go faster.', ['Go.', 'Go faster.']),
])
def test_real_repeat_and_similar_looking_word(line, expected):
    stream = StreamingText()
    done, _ = stream.push(['▁'+word for word in line.split()], 2, 0)
    assert done + stream.push([], 2.4, .32)[0] == expected


def test_real_pause_and_timeout_keep_both_sides():
    stream = StreamingText()
    stream.push(['▁We','▁left','.'], 1, 0)
    done, _ = stream.push(['▁We','▁left','▁today','.'], 1.8, 0)
    assert done + stream.push([], 2.3, .4)[0] == ['We left.', 'We left today.']
    done, _ = stream.push(['▁We','▁left','.', '▁We'], 3, 0)
    done += stream.push([], 3.65, .1)[0]
    assert done == ['We left.']
    assert stream.push([], 5.6, 2)[0] == ['We']


def test_context_after_short_opening_is_previewed_not_cut():
    stream = StreamingText()
    stream.push(['▁So', '▁in', '▁school'], 1, 0)
    assert stream.push([], 2.3, 1.25) == ([], 'So in school')
    assert stream.push([], 3, 1.8) == ([], 'So in school')
    assert not stream.push(['▁I','▁studied','▁art','.'], 3.1, 0)[0]
    assert stream.push([], 3.4, .21)[0] == ['So in school I studied art.']
    stream.push(['▁During','▁lunch'], 4, 0)
    assert stream.push([], 7, 3)[0] == ['During lunch']


def test_complete_short_sentence_never_waits_for_opener_timeout():
    stream = StreamingText()
    stream.push(['▁We', '▁left'], 1, 0)
    assert stream.push([], 1.91, .87)[0] == ['We left']
    assert stream.push(['▁In','▁March','.'], 2, 0) == ([], 'In March.')
    assert stream.push([], 2.3, .25)[0] == ['In March.']


def test_dot_in_its_own_packet_does_not_publish_wrong_translation():
    t = StreamingText()
    assert t.push(['▁I', '▁left', '.'], 1, 0) == ([], '')
    assert t.push(['▁I', '▁left'], 1.16, 0) == ([], '')
    assert t.push(['▁my', '▁phone', '.'], 1.32, 0)[1] == 'I left my phone.'
    assert t.push([], 1.6, .25)[0] == ['I left my phone.']


def test_late_dot_does_not_destroy_a_real_pause():
    t = StreamingText()
    t.push(['▁I','▁left'], 1, 0)
    t.push([], 1.5, .5)
    assert t.push(['.', '▁I', '▁left', '▁yesterday', '.'], 1.8, 0)[0] == ['I left.']


def test_explicit_negation_is_not_a_restart():
    t = StreamingText()
    t.push(['▁I', '▁did', '.', '▁I', '▁did', '▁n'], 1, 0)
    assert t.push(['ot', '.'], 1.16, 0)[0] == ['I did.']
    assert t.push([], 1.5, .1)[0] == ['I did not.']


@pytest.mark.parametrize('head,rest', [
    ('She said', 'she would call later'), ('We need', 'to go now'),
    ('I think', 'it’s fine'), ('They wanted', 'to try again'),
    ('The plan', 'was to leave early'), ('I think we', 'should leave before noon'),
    ('It’s going', 'to rain'), ('I left', 'my phone in the kitchen'),
])
def test_restart_only_within_a_speech_turn(head, rest):
    words = ['▁' + word for word in head.split()]
    full = words + ['▁' + word for word in rest.split()] + ['.']
    for split in range(len(words) + 1):
        t = StreamingText()
        assert not t.push(words + ['.'] + full[:split], 1, 0)[0]
        assert not t.push(full[split:], 1.12, 0)[0]
        assert t.push([], 1.4, .25)[0] == [f'{head} {rest}.']

    # An explicit 120M acoustic endpoint separates utterances. It is
    # stronger evidence than a predicted period in the Unified stream.
    t = StreamingText()
    assert t.push(words + ['.', None], 1, 0)[0] == [head + '.']
    t.push(full, 1.12, 0)
    assert t.push([], 1.4, .25)[0] == [f'{head} {rest}.']
