"""Keep a completed idea while the next phrase is still moving around it."""
from livesub.slots import DisplaySlots


def frame(s, at, en=None, zh=None):
    if en:
        s.feed('pen', 1, en, 1)
    if zh:
        s.feed('pzh', 1, 1, zh)
    s.advance(now=10 + at, movie=True)
    return s.lines()['cz']


def test_wait_for_noun_before_replacing_a_clause_with_an_ordinal_gap():
    s = DisplaySlots()
    en = 'But we finished most of our work'
    base = '但我们做完了大部分任务'
    assert frame(s, 0., en, base) == base
    placeholder = '不过我们在第二……里就完成了绝大部分工作'
    assert frame(s, .44, en + ' on the second', placeholder) == base
    assert frame(s, .60) == base
    completed = '但第二天我们就完成了大部分工作'
    assert frame(s, .64, en + ' on the second day', completed) == completed


def test_coalesce_broad_reorders_but_deliver_final_immediately():
    s = DisplaySlots()
    lead = 'Our group set out early'
    a = '我们小组一早就出发了'
    assert frame(s, 0., lead, a) == a
    assert frame(s, .24, lead + ' in the winter', '冬日清晨，团队便动身上路了。') == a
    s.feed('fen', 1, lead + ' in the winter.')
    z = '冬天，我们小组很早就出发了。'
    s.feed('fzh', 1, '', z)
    assert frame(s, .28) == z


def test_two_large_reorders_share_one_reading_interval():
    s = DisplaySlots()
    en = 'We packed'
    base = '我们打包了'
    assert frame(s, 0., en, base) == base
    assert frame(s, .24, en + ' early', '很早就收拾好行李了') == base
    latest = '出发前行李早已收拾妥当'
    assert frame(s, .32, en + ' early before leaving', latest) == base
    assert frame(s, .40) == latest


def test_unchanged_prefix_and_insertion_do_not_count_as_lost_text():
    assert not DisplaySlots._large_rewrite('大家都到了。', '大家昨天都到了！')
    assert not DisplaySlots._large_rewrite('今天很冷', '今天真冷')
    assert DisplaySlots._large_rewrite('大家都到了', '来宾已经抵达')


def test_a_new_generation_cannot_inherit_the_last_placeholders_timeout():
    s = DisplaySlots()
    assert frame(s, 0., 'We will discuss', '我们会讨论') == '我们会讨论'
    assert frame(s, .4, 'We will discuss the plan', '今天谈谈这个计划……') == '我们会讨论'
    s.feed('pen', 1, 'She laughed', 2)
    s.feed('pzh', 1, 2, '她笑了')
    assert frame(s, .44) == '她笑了'
    assert frame(s, .96) == '她笑了'


def test_a_new_ordinal_is_no_reason_to_hold_a_real_negative():
    s = DisplaySlots()
    en = 'The second train'
    frame(s, 0., en, '第二班车来了')
    updated = '第二班车没有到……'
    assert frame(s, .28, en + ' did not arrive', updated) == updated
