"""字幕行的滚动/尾随窗口（纯逻辑，无 AppKit——本模块必须可单测）"""


def tail_page(text, avail, width_of, start=0):
    """流式行的尾随窗口：返回起点 s，使 text[s:] 是放得进 avail 宽度的最长后缀——
    最新文字永远在窗口里。

    为什么要尾随：固定速度横向滚动（每拍 1 字符 ≈ 6.7 字/秒）追不上语速
    （240wpm 英文 ≈ 24 字符/秒），文本一旦超宽，可视窗口就越来越落后，
    长段说到后半就再也看不到新词（模拟 12s 时落后语音 4.2s）。

    窗口按"词"整页前跳：拉丁文字跳到下一个空格之后，CJK 等无空格文字逐字——
    页内文字不动，比逐字滑动可读。start 传上一拍的起点：同一句在生长时从那里
    接着跳，不必每拍从头算。width_of(str)→float 给一段文字的显示宽度。"""
    n = len(text)
    s = start if 0 <= start < n else 0
    if width_of(text[s:]) <= avail:
        return s
    while s < n:
        nxt = text.find(' ', s)
        s = nxt + 1 if text[s].isascii() and nxt != -1 else s + 1
        if width_of(text[s:]) <= avail:
            break
    return s


def movie_page(text, avail, width_of):
    """观影字幕保留当前句的最后两行，逐行填满，新增文字不反复改变首行。"""
    text = ' '.join(text.split())
    rows = []
    while text and width_of(text) > avail:
        # 整段测宽能正确处理字体回退和字符间距。最少消费一个字符。
        lo, hi = 1, len(text)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if width_of(text[:mid]) <= avail:
                lo = mid
            else:
                hi = mid
        if lo < len(text) and text[lo - 1].isascii() and text[lo].isascii():
            boundary = text.rfind(' ', 0, lo + 1)
            if boundary > 0:
                lo = boundary
        if lo > 1 and text[lo:lo + 1] in ('。', '，', '、', '？', '！', '；', '：'):
            lo -= 1
        rows.append(text[:lo].rstrip())
        text = text[lo:].lstrip()
    if text:
        rows.append(text)
    return '\n'.join(rows[-2:])
