"""Distinguish the person setting an exam from someone sitting it."""

import pytest

from livesub.terms import translation_terms


@pytest.mark.parametrize('previous,source', [
    ('', 'Like other teachers, I made quizzes'),
    ('', 'The teacher made a new test overnight.'),
    ('', 'The teacher made the test.'),
    ('', 'As a teacher I make weekly tests for my classes.'),
    ('', 'Our instructor makes short quizzes and tests.'),
    ('', 'I made a practice test for my students.'),
    ('I teach mathematics.', 'I made some quizzes.'),
    ("I'm a teacher.", 'Then I made an exam.'),
    ('I taught high school in London.', 'I made a test.'),
])
def test_author_gets_an_assessment_glossary(previous, source):
    assert 'make 编写' in translation_terms(source, previous)


@pytest.mark.parametrize('previous,source', [
    ('', 'A teacher asked me to take a quiz.'),
    ('', 'I made a test.'),
    ('', 'The teacher made us take tests.'),
    ('', 'The teacher made a test easier.'),
    ('', 'I made test results available to the teacher.'),
    ('', 'The student made a quiz for the teacher.'),
    ('', 'As a teacher I made a weekly blood test appointment.'),
    ('', 'The teacher made software tests.'),
    ('', 'My teacher made me make a test.'),
    ('', 'The teacher made quizzes mandatory.'),
    ('', 'The teacher made a test run.'),
    ('', 'The teacher made the test'),
    ('', 'The teacher made quizzes and tests available online.'),
    ('', 'The teacher made the test available online.'),
    ('I am a teacher.', 'I made a test call.'),
    ('I am a teacher.', 'I made test-driven lessons.'),
    ('I am a science teacher.', 'I made a test in the laboratory.'),
    ('I met my math teacher.', 'I made a test.'),
    ('I am a teacher.', 'My students made tests.'),
    ('I was teaching in April.', 'The engineer made tests.'),
    ('', 'And as a teacher I made'),
])
def test_learner_or_unrelated_sense_does_not_force_authorship(previous, source):
    assert translation_terms(source, previous) == ()
