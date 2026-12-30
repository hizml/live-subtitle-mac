"""Multiple draft arrivals before a single repaint must preserve gap evidence."""
from livesub.slots import DisplaySlots


def test_substantial_gap_insertion_queued_in_the_same_frame():
    screen = DisplaySlots()
    source = 'We have some good news about the project'
    shown = '我们今天一起与大众分享这个消息，向大家表示感谢'
    left = '我们今天一起与大众分享这个消息，祝愿大家'
    right = '……的明天'
    screen.feed('pen', 1, source, 1)
    screen.feed('pzh', 1, 1, shown)
    screen.advance(now=10., movie=True)
    screen.feed('pen', 1, source + ' and the years ahead', 1)
    screen.feed('pzh', 1, 1, left + right)
    filled = left + '迎来美好' + right
    screen.feed('pzh', 1, 1, filled)
    screen.advance(now=10.40, movie=True)
    assert screen.lines()['cz'] == filled
