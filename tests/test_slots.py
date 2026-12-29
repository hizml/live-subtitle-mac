"""显示槽位模型单测（纯逻辑）"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
from livesub.slots import DisplaySlots


def test_stream_then_finalize():
    s = DisplaySlots()
    s.feed('pen', 1, o='Hello wor')
    s.advance()
    ln = s.lines()
    assert ln['ce'] == 'Hello wor …'
    # 完整句+中文就位（跟译即可）且下一句已有槽 → 推进
    s.feed('pen', 2, o='Second')
    s.feed('fen', 1, o='Hello world.')
    s.feed('pzh', 1, t='你好世')
    s.last_roll = 0
    s.advance(now=time.time())
    assert s.disp == 2      # 跟译(2B同款)放行——快语速不排队落后
    ln = s.lines()
    assert ln['pe'] == 'Hello world.'
    assert ln['pz'] == '你好世'   # 精修未到先显示跟译
    assert ln['ce'] == 'Second …'
    s.feed('fzh', 1, t='你好世界')
    assert s.lines()['pz'] == '你好世界'   # 精修迟到原位补上


def test_polish_in_place():
    """zh_late兜底滚上去后，迟到的精修在上一段原位补齐"""
    s = DisplaySlots(min_dwell_sec=1.5, zh_late_sec=15.0)
    s.feed('pen', 1, o='Sentence o')   # 真实时序：先有流式残句，跟译才落到这一句槽上
    s.feed('pzh', 1, t='跟译垫底')
    s.feed('pen', 2, o='Next')
    s.feed('fen', 1, o='Sentence one.')
    s.slots[1]['fen_ts'] = 100; s.slots[1]['ts'] = 100; s.last_roll = 0
    s.advance(now=120)               # 精修迟迟不来 → 兜底滚（pz=跟译垫底）
    assert s.disp == 2
    assert s.lines()['pz'] == '跟译垫底'
    s.feed('fzh', 1, t='精修版本')   # 精修迟到 → 原位替换
    assert s.lines()['pz'] == '精修版本'


def test_cjk_passthrough_hides_en():
    s = DisplaySlots(min_dwell_sec=1.5)
    s.feed('fen', 1, o='中文句子。')
    s.feed('fzh', 1, t='中文句子。')     # 直通句精修即原文
    s.feed('pen', 2, o='Next')
    s.last_roll = 0
    s.advance(now=time.time() + 2)
    assert s.lines()['pe'] == ''   # 与中文相同 → 藏英文
    assert s.lines()['pz'] == '中文句子。'


def test_fuse_skips_stuck_sentence():
    s = DisplaySlots()
    s.feed('fen', 1, o='sentence 1')
    s.feed('fzh', 1, t='中一')
    s.feed('pen', 2, o='sentence 2 streaming')
    s.last_roll = 0
    s.advance(now=time.time())
    assert s.disp == 2   # 正常推进（fen1+中文到位且槽2存在）
    # 句2 永无 fen，句3 有槽 → 保险丝跳过
    s.feed('pen', 3, o='sentence 3')
    s.slots[2]['ts'] = 0   # 模拟句2槽超时
    s.advance(fuse_sec=1.0, now=9999999999)
    assert s.disp == 3


def test_prune_old_slots():
    s = DisplaySlots()
    t = 100.0
    for i in range(1, 5):
        s.feed('fen', i, o=f's{i}')
        s.feed('fzh', i, t=f'中{i}')
        s.feed('pen', i + 1, o=f'p{i+1}')
        s.advance(now=t)
        t += 2.0   # 模拟停留期满
    assert s.disp == 5
    assert set(s.slots.keys()) <= {4, 5}


def test_dwell_auto_by_length_and_backlog():
    """停留自适应：正比中文行字数（阅读时间）；后面已积压定格句 → 压到下限追赶"""
    s = DisplaySlots()   # 下限0.6
    s.feed('fen', 1, o='en1')
    s.feed('fzh', 1, t='一二三四五六七八九十')   # 10字 → 10/7+0.4 ≈ 1.8s
    s.feed('pen', 2, o='x')
    s.last_roll = 0
    s.advance(now=1.0)                    # 不足阅读时间 → 不滚
    assert s.disp == 1
    s.advance(now=2.0)                    # 读完了 → 滚
    assert s.disp == 2
    # 积压：句3、句4都已定格在后面（跳过下一句还有）→ 句2停留压到下限0.6追赶
    s.feed('fen', 3, o='en3')
    s.feed('fzh', 3, t='三三三')
    s.feed('fen', 4, o='en4')
    s.feed('fzh', 4, t='四四四')
    s.feed('fen', 2, o='en2')
    s.feed('fzh', 2, t='二二二二二二二二二二')
    s.last_roll = 0
    s.advance(now=0.8)                    # 想要1.8s，但积压 → 0.6下限 → 滚
    assert s.disp == 3


def test_state_reset():
    s = DisplaySlots()
    s.feed('pen', 1, o='x')
    s.state_reset()
    assert s.slots == {} and s.disp == 1


def test_burst_no_skip():
    """连发两句同批到达：排队展示，中间句不跳过（漏翻显示根因的回归）"""
    s = DisplaySlots(min_dwell_sec=1.5)
    s.feed('fen', 1, o='sentence one.')
    s.feed('fzh', 1, t='句一中文')
    s.feed('fen', 2, o='sentence two.')
    s.feed('pen', 3, o='p3')
    s.advance(now=100)          # 第一步：句1中文已就位才让位
    assert s.disp == 2
    assert s.lines()['pe'] == 'sentence one.'
    s.advance(now=100.5)        # 停留不足 → 不许让位，句1继续展示
    assert s.disp == 2
    s.feed('fzh', 2, t='句二中文')
    s.advance(now=102)          # 停留期满+句2精修就位 → 句2接班
    assert s.disp == 3
    assert s.lines()['pe'] == 'sentence two.'


def test_zh_gate_blocks_naked_en():
    """军令：裸英文不许滚（漏翻感）；跟译就位即滚；连跟译都没有由 zh_late 兜底"""
    s = DisplaySlots(min_dwell_sec=1.5, zh_late_sec=15.0)
    s.feed('fen', 1, o='naked english.')
    s.feed('fen', 2, o='sentence two.')
    s.feed('pen', 3, o='p3')
    s.slots[1]['fen_ts'] = 100; s.slots[1]['ts'] = 100; s.last_roll = 0
    s.advance(now=102)          # 停留满但句1无任何中文 → 不滚
    assert s.disp == 1
    s.feed('pzh', 1, t='跟译中文')
    s.advance(now=104)          # 跟译到 → 滚
    assert s.disp == 2
    # zh_late 兜底路径
    s2 = DisplaySlots(min_dwell_sec=1.5, zh_late_sec=15.0)
    s2.feed('fen', 1, o='stuck.')
    s2.feed('fen', 2, o='next.')
    s2.slots[1]['fen_ts'] = 100; s2.slots[1]['ts'] = 100; s2.last_roll = 0
    s2.advance(now=120)         # 连跟译都20s没来（链路异常）→ 兜底放行
    assert s2.disp == 2


# ─── 定格后当前段显示定格内容（旧版只读流式残句：残缺/重复/空行）───

def test_final_text_replaces_stale_partial_in_current_row():
    """说完一句后停顿：当前段必须换成定格文本；精修到了要显示（旧版停在上一拍残句）"""
    s = DisplaySlots()
    s.feed('pen', 1, o='Today we are going to')
    s.feed('pzh', 1, t='今天我们要')
    assert s.lines()['ce'] == 'Today we are going to …'
    s.feed('fen', 1, o='Today we are going to talk about subtitles.')   # 后面没有新句
    assert s.lines()['ce'] == 'Today we are going to talk about subtitles.'   # 不缺尾巴、不带 …
    assert s.lines()['cz'] == '今天我们要'                 # 精修未到先显示跟译
    s.feed('fzh', 1, t='今天我们来谈谈字幕。')
    assert s.lines()['cz'] == '今天我们来谈谈字幕。'       # 精修在当前段原位显示


def test_burst_second_sentence_shows_text_not_blank():
    """同拍连发的第 2 句从未流式过：旧版当前段两行皆空"""
    s = DisplaySlots()
    s.feed('fen', 1, o='First.')
    s.feed('fzh', 1, t='一。')
    s.feed('fen', 2, o='Second.')
    s.feed('fzh', 2, t='二。')
    s.feed('pen', 3, o='Third')
    s.last_roll = 0
    s.advance(now=time.time() + 5)
    assert s.disp == 2
    assert s.lines()['ce'] == 'Second.'
    assert s.lines()['cz'] == '二。'


def test_next_sentence_head_not_duplicated_in_current_row():
    """流式残句多带了下一句的开头：定格后不得在当前段重复"""
    s = DisplaySlots()
    s.feed('pen', 1, o='You can change the font size. And if you switch to')
    s.feed('fen', 1, o='You can change the font size.')
    assert s.lines()['ce'] == 'You can change the font size.'


# ─── 待发槽作废 与 译文认主 ───

def test_pclear_removes_stale_pending():
    """碎渣被丢弃/残句被 ASR 撤回：待发槽必须清掉，否则作为"下一句"被滚入霸屏"""
    s = DisplaySlots()
    s.feed('pen', 1, o='The')                 # 第一句刚起头就成了待发槽
    assert s.lines()['ce'] == 'The …'
    s.feed('pclear', 1)
    assert s.lines()['ce'] == '' and 1 not in s.slots


def test_translation_lands_only_on_its_own_text_generation():
    """管线格式：pen 的代号在 t 位、pzh 的代号在 o 位"""
    s = DisplaySlots()
    s.feed('pen', 1, 'abc', 7)
    s.feed('pzh', 1, 6, '旧译')          # 上一代的在途结果
    assert s.lines()['cz'] == ''
    s.feed('pzh', 1, 7, '新译')
    assert s.lines()['cz'] == '新译'


def test_late_translation_for_cleared_slot_ignored():
    s = DisplaySlots()
    s.feed('pen', 1, 'abc', 7)
    s.feed('pzh', 1, 7, '译')
    s.feed('pclear', 1)                  # 这段被撤回
    s.feed('pen', 1, 'xyz', 8)           # 新文本复用同一槽号
    s.feed('pzh', 1, 7, '译')            # 旧译迟到 → 不许贴到新文本上
    assert s.lines()['ce'] == 'xyz …' and s.lines()['cz'] == ''
    s.feed('pzh', 1, 99, '幽灵')         # 槽在但代号对不上：不得上屏
    assert s.lines()['cz'] == ''
    s.feed('pclear', 1)
    s.feed('pzh', 1, 99, '幽灵')         # 槽不存在的译文不得新建槽
    s.feed('fzh', 42, t='幽灵')
    assert 42 not in s.slots
    assert s.lines()['cz'] == ''


def test_pclear_never_drops_a_finalized_sentence():
    """说了的话不许被清掉：pclear 只对待发槽有效"""
    s = DisplaySlots()
    s.feed('fen', 1, o='Said.')
    s.feed('fzh', 1, t='说了。')
    s.feed('pclear', 1)
    assert s.lines()['ce'] == 'Said.' and s.lines()['cz'] == '说了。'
