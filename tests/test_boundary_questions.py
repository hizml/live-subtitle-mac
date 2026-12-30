"""Pauses that resemble an endpoint without being one. No model or wall clock."""
import pytest

from livesub.parakeet import StreamingText


def pieces(phrase):
    return ['▁' + word for word in phrase.split()]


def through_pause(head, continuation, expected, *, age=.41, quiet=.60):
    stream = StreamingText()
    first, _ = stream.push(pieces(head), 1., quiet - age)
    assert not first
    # A preview may be visible here. It must remain revisable.
    cut, _ = stream.push([], 1. + age, quiet)
    assert not cut, f'premature endpoint: {cut}'
    after, _ = stream.push(continuation, 1. + age + .16, 0.)
    last, _ = stream.push([], 1. + age + .48, .32)
    assert after + last == [expected]
    assert stream.push([], 4.7, 3.) == ([], '')


@pytest.mark.parametrize('head', [
    'What is your name',
    'Are you ready',
    'Will you leave',
])
def test_question_keeps_a_late_question_mark(head):
    through_pause(head, ['?'], head + '?')


@pytest.mark.parametrize('head,rest', [
    ('The United States', 'will respond tomorrow'),
    ('She was born in New', 'York City'),
    ('We visited San', 'Diego'),
    ('The report is due on January', 'fifth next year'),
    ('The cost is negative', 'five dollars'),
])
def test_incomplete_names_dates_and_quantities(head, rest):
    through_pause(head, pieces(rest) + ['.'], f'{head} {rest}.')


@pytest.mark.parametrize('head, suffix, rest', [
    ('They are un', ['likely'], 'to win'),
    ('We have dis', ['ag', 'reed'], 'before'),
    ('I was mis', ['under', 'stood'], 'again'),
])
def test_subword_does_not_drop_a_negative_prefix(head, suffix, rest):
    # The first continuation is a suffix, not a new SentencePiece word.
    through_pause(head, suffix + pieces(rest) + ['.'],
                  f'{head}{"".join(suffix)} {rest}.', age=.48, quiet=.62)


def test_spoken_no_must_not_be_read_as_a_number():
    stream = StreamingText()
    first, _ = stream.push(pieces('She said no') + ['.'], 1., .10)
    done, _ = stream.push([], 1.95, .95)
    assert first + done == ['She said no.']
    next_done, _ = stream.push(pieces('3 people left') + ['.'], 2., 0.)
    last, _ = stream.push([], 2.32, .24)
    assert next_done + last == ['3 people left.']


@pytest.mark.parametrize('head, rest', [
    ('Read item No', '5 before signing'),
    ('We meet on Jan', '5 at noon'),
])
def test_number_or_date_reference_waits_for_digits(head, rest):
    stream = StreamingText()
    assert not stream.push(pieces(head) + ['.'], 1., .07)[0]
    assert not stream.push([], 1.56, .63)[0]
    done, _ = stream.push(pieces(rest) + ['.'], 1.66, 0.)
    last, _ = stream.push([], 1.98, .3)
    assert done + last == [f'{head}. {rest}.']


def test_explicit_question_can_close_without_the_next_speaker():
    stream = StreamingText()
    now, _ = stream.push(pieces('Are you ready') + ['?'], 1., 0.)
    later, _ = stream.push([], 1.30, .30)
    assert now + later == ['Are you ready?']


def test_complete_statement_still_gets_the_early_pause():
    stream = StreamingText()
    assert not stream.push(pieces('They have finished'), 1., .19)[0]
    done, _ = stream.push([], 1.41, .60)
    assert done == ['They have finished']
    assert stream.push(['.'], 1.58, .72) == ([], '')


@pytest.mark.parametrize('partitive', ['all', 'most', 'both', 'half', 'many'])
def test_length_limit_respects_partitives(partitive):
    # The first two words after "all" arrive in a single packet. Neither
    # "of" nor its article is a reason to detach the final noun.
    stream = StreamingText()
    left = 'The city planners wanted everyone to see how a fairly simple new proposal could change nearly ' + partitive
    phrase = left + ' of the local plans'
    assert len(phrase.split()) == 21
    first, _ = stream.push(pieces(left), 1., 0.)
    mid, _ = stream.push(pieces('of the'), 1.07, 0.)
    end, _ = stream.push(pieces('local plans') + ['.'], 1.25, 0.)
    final, _ = stream.push([], 1.56, .21)
    assert first + mid + end + final == [phrase + '.']


def test_delayed_colon_does_not_lead_a_new_subtitle():
    stream = StreamingText()
    stream.push(pieces('They had finished'), 1., .08)
    assert stream.push([], 1.65, .70)[0] == ['They had finished']
    stream.push([':', '▁next', '▁came', '▁the', '▁results', '.'], 2., 0.)
    assert stream.push([], 2.35, .24)[0] == ['Next came the results.']


def test_early_deadline_requires_stable_words_and_a_pause():
    stream = StreamingText()
    stream.push(pieces('We have arrived'), 2., .04)
    assert stream.push([], 2.1, .66) == ([], 'We have arrived')
    assert stream.push([], 2.55, .13) == ([], 'We have arrived')
    assert stream.push([], 3., .60) == (['We have arrived'], '')


def test_explicit_stop_beats_silence_without_delaying_preview():
    stream = StreamingText()
    text = 'The whole team arrived safely'
    assert stream.push(pieces(text) + ['.'], 3., 0.) == ([], text + '.')
    assert stream.push([], 3.16, 0.) == ([text + '.'], '')


def test_complete_clause_has_bounded_wait_in_steady_background_noise():
    stream = StreamingText()
    text = 'The last delivery has arrived'
    stream.push(pieces(text), 1., 0.)
    assert stream.push([], 1.5, .02) == ([], text)
    assert stream.push([], 2.55, .02) == ([text], '')
