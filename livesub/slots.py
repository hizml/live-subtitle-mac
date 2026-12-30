"""显示槽位模型（纯逻辑，无 AppKit——本模块必须可单测）

每句话一个槽（en/zh 的流式与定格各字段），显示推进只看"当前句是否定格"。
消息只写自己的槽 → 早到晚到各安其位，竞态在结构上不可能。
"""

import re
import time
from difflib import SequenceMatcher


_ORDINAL = r'第[一二三四五六七八九十百0-9]+'
_ORDINAL_GAP = re.compile(_ORDINAL + '…')
_ORDINAL_UNIT = re.compile(_ORDINAL + '[年月周天次]')


class DisplaySlots:
    # 停留时长自动推导的人体常数（非系统拍脑门数）：
    # 中文字幕舒适阅读 ~7字/s；眼球跳到新句 ~0.4s；上界防长句霸屏
    READ_CPS = 7.0
    DWELL_EYE = 0.4
    DWELL_CAP = 2.5
    RETRACTION_GRACE = .16
    INTERIOR_GAP = .65   # Time since the last visible change, not per draft.
    UNFINISHED_GRACE = .39
    SUBSTITUTION_GAP = .36
    OPEN_PHRASE_GAP = .48
    TRAILING_GAP = .24   # A short draft ending in an unfilled gap.
    REWRITE_GAP = .22  # Coalesce conflicting drafts only, never delay finals.

    def __init__(self, fuse_sec=12.0, min_dwell_sec=0.6, zh_late_sec=15.0):
        self.slots = {}
        self.disp = 1
        self.fuse_sec = fuse_sec
        self.min_dwell_sec = min_dwell_sec   # 停留下限（防短句闪没；积压追赶时也压到此值）
        self.zh_late_sec = zh_late_sec       # 中文精修迟到的最后忍耐（翻译链路异常兜底，非拥堵设计）
        self.last_roll = 0.0

    def feed(self, kind, seq, o='', t=''):
        """写入一条消息到对应句子的槽。kind: pen/pzh/fen/fzh/pclear。
        消息格式即管线投递的元组 (kind, o, t, seq)：英文在 o 位、中文在 t 位；
        pen 的 t / pzh 的 o 是文本代号（同一段流式文本每被作废一次换一代）"""
        if kind == 'pclear':
            # 待发作废：槽里只剩被撤回/被当碎渣丢弃的流式残句，留着会被当成"下一句"滚入。
            # 已定格的句子是说了的话，任何清除都不许动它
            s = self.slots.get(seq)
            if s is not None and not s.get('en_final'):
                del self.slots[seq]
            return
        if kind in ('pzh', 'fzh'):
            # 译文只落到已存在的句槽：槽不存在 = 已被清掉 / 会话已复位 / 早已滚过。
            # 迟到的结果若新建槽，会变成"幽灵下一句"或孤悬的旧数据
            s = self.slots.get(seq)
            if s is None:
                return
            if kind == 'fzh' or s.get('gen') == o:
                # 跟译只贴回它翻译的那一代文本（槽被清后重建 = 换了文本，旧译文作废）
                # The queue can replace a gap twice before the next tick.
                # Keep its first form even if no timer saw it.
                partial = s.get('zh_partial', '')
                if (kind == 'pzh' and partial != s.get('movie_text') and '…' in partial
                        and self._gap_insertion(partial, t) >= 4):
                    s.setdefault('held_gap', partial)
                s.pop('movie_pending', None)
                s['ts'] = time.time()
                s['zh_final' if kind == 'fzh' else 'zh_partial'] = t
            return
        s = self.slots.setdefault(seq, {})
        s['ts'] = time.time()
        if kind == 'pen':
            if s.get('gen') != t:
                s.pop('zh_partial', None)
                s.pop('movie_pending', None)
                s.pop('movie_text', None)
                s.pop('movie_source', None)
                s.pop('movie_since', None)
                s.pop('movie_wait', None)
                s.pop('movie_final', None)
                s.pop('retract_until', None)
                s.pop('cut_until', None)
                s.pop('title_until', None)
                s.pop('gap_until', None)
                s.pop('held_gap', None)
                s.pop('rewrite_after', None)
                s.pop('last_was_edit', None)
            s['en_partial'] = o
            s['gen'] = t
        elif kind == 'fen':
            if not o.startswith(s.get('en_partial', '')):
                # Never release a queued rewrite for a suffix that the
                # recognizer has already moved into the next sentence.
                s.pop('movie_pending', None)
                if s.get('movie_text'):
                    s['zh_partial'] = s['movie_text']
            s['en_final'] = o
            s.setdefault('gen', '')   # 未经流式直接定格（同拍连发的后续句）：无代号
            if 'fen_ts' not in s:
                s['fen_ts'] = time.time()   # 英文定格时刻：中文迟到的计时起点

    def state_reset(self):
        self.slots, self.disp, self.last_roll = {}, 1, 0.0

    def _dwell(self, cur):
        """本句停留时长自动推导：正比中文行字数（阅读时间+眼球换行）。
        后面已积压定格句（跳过下一句还有）→ 压到下限追赶——停留时长由
        '字数 + 积压'两个实时变量决定，不再用固定魔法数"""
        zh = cur.get('zh_final') or cur.get('zh_partial') or ''
        n = len([c for c in zh if not c.isspace()])
        want = n / self.READ_CPS + self.DWELL_EYE
        backlog = any(self.slots.get(k, {}).get('en_final')
                      for k in self.slots if k > self.disp + 1)
        if backlog:
            return self.min_dwell_sec
        return max(self.min_dwell_sec, min(want, self.DWELL_CAP))

    def _edit_gap(self, visible, shown, draft, words, extended):
        """Return the minimum reading interval and whether to hold a retraction."""
        growth = len(draft) - len(visible)
        # Short placeholders frequently arrive just before the noun. Keep
        # the most recent translation rather than painting an empty ending.
        placeholder = (draft.endswith('……') and growth <= 5
                       or draft.endswith(('的', '一个')) and growth <= 1)
        gap = 0.
        if len(visible) <= 7 and placeholder:
            gap = self.OPEN_PHRASE_GAP
        elif growth - draft.count('…') < 3 and not draft.endswith(('。', '！', '？', '，')):
            gap = self.SUBSTITUTION_GAP
        # A minor insertion after an unchanged source is a local edit, not
        # new speech. Avoid an extra repaint before a fuller translation.
        if (not extended and 0 < growth <= 3 and len(visible) >= 8
                and draft.startswith(visible[:-3]) and draft.endswith(visible[-2:])):
            return self.SUBSTITUTION_GAP, False
        if len(visible) < 6 or words < 6 or draft.startswith(visible[:-3]):
            return gap, False

        # New information completing an open phrase needs only one reading
        # interval. Don't start a second timer when the missing noun arrives.
        if '…' not in draft and '..' not in draft:
            punctuated = ((growth >= 3 or (extended and growth >= 0 and visible.endswith(("的", "了", "个"))))
                          and draft.endswith(('。', '！', '？'))
                          and not shown.endswith(('。', '！', '？')))
            fills_gap = (extended and growth >= 0 and draft[-1].isalnum()
                         and not draft.endswith(('的', '个', '是', '了'))
                         and (visible.endswith(('的', '个', '为了', '，我', '，他', '，她', '，我们'))
                              or re.search(r'(?:比如|例如|诸如).{0,3}$', visible)))
            if punctuated or fills_gap:
                return max(gap, self.SUBSTITUTION_GAP), False
        gap = self.INTERIOR_GAP if len(visible) >= 14 else .58
        return gap, growth <= 1 or '…' in draft

    @staticmethod
    def _gap_insertion(before, after):
        """How much was inserted before the same literal ellipsis?"""
        left, mark, right = before.partition('…')
        if mark and after.startswith(left) and after.endswith(mark + right):
            return len(after) - len(before)
        return -1

    @staticmethod
    def _title_insertion(visible, draft):
        # Inserting an author before an intact title is a local edit.
        lead, mark, title = visible.partition('《')
        return (len(draft) > len(visible) and bool(mark) and title.endswith('》')
                and draft.startswith(lead) and draft.endswith(mark + title))

    @staticmethod
    def _amount_changed(shown, draft):
        # A written price or measurement can change just like a digit.
        # Restrict it to a change in-place so other uses keep their hold.
        amount = r'[零〇一二两三四五六七八九十百千万亿]+(?=美元|元|公里|公斤|米|分钟|小时|秒)'
        return (shown != draft and re.search(amount, shown) is not None
                and re.sub(amount, '#', shown) == re.sub(amount, '#', draft))

    @staticmethod
    def _large_rewrite(visible, draft):
        """A punctuation edit or a pure insertion doesn't take words away."""
        before, after = (re.sub(r'\W', '', text) for text in (visible, draft))
        if len(before) < 3 or after.startswith(before):
            return False
        # Bound work on the UI thread for unusually long unpunctuated lines.
        if max(len(before), len(after)) > 160:
            return False
        match = SequenceMatcher(None, before, after, autojunk=False)
        return len(before) - sum(m.size for m in match.get_matching_blocks()) >= 2

    def _stable_draft(self, cur, now):
        """Publish extensions immediately. Within one short reading interval,
        keep just the latest conflicting rewrite and release it on a UI tick."""
        draft = cur.pop('movie_pending', None) or cur.get('zh_partial')
        if not draft or cur.get('zh_final'):
            return
        shown = cur.get('movie_text', '')
        visible = shown.rstrip('。，、！？…,.!? ')
        source = cur.get('en_partial', '')
        previous = cur.get('movie_source', '')
        # A short modifier after 的 can become a spurious book title.
        # Keep the prior text for at most one interval, giving the noun
        # time to arrive. Explicit quotes in the source remain immediate.
        if (previous and source.startswith(previous + ' ') and visible.endswith('的')
                and draft.startswith(visible + '《')
                and re.fullmatch(r'《[\u4e00-\u9fff]{0,3}》?', draft[len(visible):])
                and not re.search(r'[《》“”"]', source)):
            until = cur.setdefault('title_until', now + self.INTERIOR_GAP)
            if now < until:
                cur['movie_pending'] = draft
                cur['zh_partial'] = shown
                return
        cur.pop('title_until', None)
        # Don't replace an intact phrase with an unfinished paraphrase.
        # A newer completion skips this hold, and numbers and negation
        # still use the ordinary correction path below.
        if (visible and draft.endswith('…') and '…' not in shown and len(visible) >= 2
                and not draft.startswith(visible) and not shown.endswith('。')
                and '，' not in draft[len(visible) - 2:] and len(draft) >= len(visible)
                and not re.search('[0-9不没无未否别]', draft + shown)):
            if now < cur.setdefault('gap_until', now + self.TRAILING_GAP):
                cur['movie_pending'] = draft
                cur['zh_partial'] = shown
                return
        cur.pop('gap_until', None)
        if visible and not draft.startswith(visible):
            deadline = cur.get('rewrite_after', 0)
            last_change = deadline - self.REWRITE_GAP
            same_clause = bool(previous and (source == previous or source.startswith(previous + ' ')))
            short = len(visible) < 3
            source_words = len(source.split())
            growing = len(draft.replace('…', '')) >= len(visible) + 5
            quantities = re.findall(r'\d+', shown)
            new_numbers = re.findall(r'\d+', draft)
            revised_number = len(quantities) == len(new_numbers) and quantities != new_numbers
            if not revised_number and not quantities and not new_numbers:
                revised_number = self._amount_changed(shown, draft)
            # A degree adverb can appear or disappear when a phrase moves.
            # 分别 is distributive. In an unfinished reordering 不过 may
            # replace 但 without reversing the meaning of the sentence.
            polarity = r'[不没未否]|(?<![特分])别|无(?!比)'
            if '…' in draft:
                polarity = r'不(?!过)|[没未否]|(?<![特分])别|无(?!比)'
            reversal = (re.findall(polarity, shown) != re.findall(polarity, draft)
                        or re.search(r"(?i)\b(not|never|except|unless|but|instead|without|no)\b|n't",
                                     source[len(previous):]))
            completing = (short and previous and len(previous.split()) == 1
                          and source.startswith(previous + ' ') and len(draft) >= len(visible))
            # A corrected number or a title expanding into a name can be
            # more misleading than a quick correction. For negations avoid
            # any extra hold, but respect the ordinary repaint interval.
            if revised_number or completing:
                deadline = 0
            elif (same_clause and not reversal and quantities == new_numbers
                  and self._title_insertion(visible, draft)):
                deadline = last_change + self.REWRITE_GAP
            elif (not reversal and previous and source.startswith(previous + ', ')
                  and len(visible) >= 14 and quantities == new_numbers
                  and draft.endswith(('，一个', '，一些', '，一种', '，一份', '，一篇', '，一本'))):
                # A new comma can change the lead-in and leave a dangling
                # classifier. Wait for its noun without holding it back.
                deadline = max(deadline, cur.setdefault('retract_until', now + self.UNFINISHED_GRACE))
            elif same_clause and not reversal:
                # A missing noun can move the entire clause. Allow one
                # bounded pause for it, independent of subsequent drafts.
                if '…' in draft and '…' not in shown and quantities == new_numbers:
                    ordinal = _ORDINAL_GAP.search(draft)
                    reordered = (not growing and len(visible) >= 6 and not quantities
                                 and not draft.startswith(visible[:-3]))
                    if ordinal or reordered:
                        deadline = max(deadline, cur.setdefault('retract_until', now + self.UNFINISHED_GRACE))
                # A possessive followed by a placeholder still lacks its
                # object. Do not paint it over a complete phrase for one tick.
                if ('的…' in draft and '…' not in shown and len(visible) >= 6
                        and quantities == new_numbers):
                    deadline = max(deadline, cur.setdefault('retract_until', now + self.UNFINISHED_GRACE))
                # A shorter ellipsis shouldn't displace a complete sentence
                # just before the missing noun arrives. The hold is shared
                # across drafts, but a richer replacement bypasses this guard.
                if ('…' in draft and '…' not in shown and quantities == new_numbers
                        and len(draft.replace('…', '')) < len(visible)
                        and (shown.endswith(('。', '！', '？'))
                             or (draft.endswith('…') and visible.startswith(draft.rstrip('…'))))):
                    until = cur.setdefault('cut_until', now + self.OPEN_PHRASE_GAP)
                    deadline = max(deadline, until)
                # A near-identical phrase ending in a bare modal is
                # often superseded as soon as the verb arrives.
                if (quantities == new_numbers and len(draft) <= len(visible) + 2
                        and draft.endswith(('能够', '可以', '打算', '想要'))):
                    deadline = max(deadline, cur.setdefault('retract_until', now + self.REWRITE_GAP))
                # Do not let a burst of mutually inconsistent drafts
                # replace the same words over and over.
                if (cur.get('last_was_edit') and not growing and len(visible) >= 4
                        and not draft.endswith(('。', '！', '？', '，'))
                        and not visible.endswith(('的', '是', '个'))
                        and ('…' not in shown or '…' in draft)
                        and not re.search(r'[0-9]', draft + shown)):
                    deadline = max(deadline, last_change + self.SUBSTITUTION_GAP)
                plain = not re.search(r'[0-9不没无未否别]', shown + draft)
                # Give retractions one bounded chance to recover, including
                # during a burst. Never restart a timer for a pending draft.
                if (plain and len(visible) >= 5
                        and (visible.startswith(draft.rstrip('。，、！？…,.!? '))
                             or len(draft) + 2 <= len(visible) or ('…' in draft and not growing))):
                    # A literal truncation must not inherit an already
                    # expiring hold from an unrelated pending substitution.
                    key = 'cut_until' if visible.startswith(draft) else 'retract_until'
                    deadline = max(deadline, cur.setdefault(key, now + self.RETRACTION_GRACE))
                if not short and source_words >= 3 and not growing:
                    if (plain and ('…' in draft or len(draft) <= len(visible))
                            and not draft.endswith(('。', '！', '？'))):
                        deadline = max(deadline, last_change + self.SUBSTITUTION_GAP)
                    if ('…' in shown and '…' in draft and len(visible) >= 6
                            and not re.search(r'[0-9]', draft + shown)):
                        deadline = max(deadline, last_change + self.SUBSTITUTION_GAP)
                    if '…' not in shown and quantities == new_numbers:
                        gap, retract = self._edit_gap(visible, shown, draft, source_words, source != previous)
                        deadline = max(deadline, last_change + gap)
                        if retract:
                            deadline = max(deadline, cur.setdefault('retract_until', now + self.UNFINISHED_GRACE))
                # When the first words of a long subtitle are stable, a
                # rewriting tail often cycles through incomplete noun phrases.
                # Keep one bounded grace period. A real completion skips it.
                # A completed 是…的 construction can also end with 的.
                complete = growing and re.search(r'是[^，。！？…]{1,10}的$', draft)
                if (len(visible) >= 14 and draft.startswith(visible[:8])
                        and quantities == new_numbers and not complete):
                    if '…' in shown:
                        if '…' in draft and not shown.endswith('…'):
                            # Keep a substantial pure insertion before the
                            # same gap on the ordinary update interval.
                            if self._gap_insertion(shown, draft) < 4:
                                deadline = max(deadline, last_change + self.INTERIOR_GAP)
                    elif ('…' in draft.rstrip('…')
                          or draft.endswith(('的', '一个', '一些', '一种', '一份', '一篇', '一本'))):
                        until = cur.setdefault('retract_until', now + self.UNFINISHED_GRACE)
                        deadline = max(deadline, until)
                    elif not draft.endswith(('。', '！', '？')):
                        deadline = max(deadline, last_change + self.SUBSTITUTION_GAP)
                # Keep a broad replacement for the normal substitution
                # interval. Don't restart the interval on every arrival.
                if (quantities == new_numbers and '…' not in shown
                        and '…' not in draft.rstrip('…')
                        and not (growing and (quantities or '，' in draft or '…' in draft))
                        and now < last_change + self.SUBSTITUTION_GAP
                        and self._large_rewrite(visible, draft)):
                    deadline = max(deadline, last_change + self.SUBSTITUTION_GAP)
                # A substantial insertion before a gap in the *pending*
                # draft should not have to wait for the full interior hold.
                if '…' in draft and quantities == new_numbers:
                    inserted = self._gap_insertion(cur.get('held_gap', ''), draft)
                    if inserted >= 4:
                        deadline = min(deadline, last_change + self.SUBSTITUTION_GAP)
                    elif inserted < 0:
                        cur['held_gap'] = draft
                else:
                    cur.pop('held_gap', None)
                # The unit completes a previously tentative ordinal.
                # Avoid a second interior-edit hold for a new time span.
                if ('…' not in draft and source != previous
                        and _ORDINAL_UNIT.search(draft)
                        and not _ORDINAL_UNIT.search(visible)
                        and len(draft) >= len(visible)):
                    deadline = min(deadline, last_change + self.REWRITE_GAP)
            if now < deadline:
                cur['movie_pending'] = draft
                cur['zh_partial'] = shown
                return
        cur.pop('held_gap', None)
        # A transient return to the visible draft doesn't start a new
        # reading interval. An actual cut has its own shorter grace period.
        for key in ('retract_until', 'cut_until'):
            if key in cur and (draft != shown or now >= cur[key]):
                del cur[key]
        if draft != shown:
            cur['last_was_edit'] = not draft.startswith(visible)
            cur['movie_source'] = source
            cur['rewrite_after'] = now + self.REWRITE_GAP
        cur['zh_partial'] = draft

    def _movie_hold(self, cur, next_ready, now):
        """观影没有上一句栏。停留从第一次可见开始，不能从入队时间开始。"""
        self._stable_draft(cur, now)
        zh = cur.get('zh_final') or cur.get('zh_partial')
        waiting = False
        if cur.get('en_final') and next_ready and not cur.get('zh_final'):
            # A visible partial may lack the last few words. Give the final
            # the same bounded chance as a line without any translation.
            since = cur.setdefault('movie_wait', now)
            # Drafts rendered while waiting must still update movie_text:
            # a later retraction should restore the most recent visible line.
            waiting = now - since < min(self.min_dwell_sec, self.zh_late_sec)
        if zh:
            first = cur.setdefault('movie_since', now)
            # 同一槽的跟译更新不重启计时。定稿与屏上跟译有差异时只多留一次。
            if (cur.get('zh_final') and not cur.get('movie_final')
                    and cur.get('movie_text', '').strip().rstrip('。．.') != zh.strip().rstrip('。．.')):
                first = cur['movie_since'] = now
            cur['movie_final'] = bool(cur.get('zh_final'))
            cur['movie_text'] = zh
            return waiting or now - first < self.min_dwell_sec
        return waiting

    def advance(self, fuse_sec=None, now=None, *, movie=False):
        """推进显示：当前句定格且下一句有槽 → 前进（停留时长按阅读时间自适应，
        连发句子排队依次展示——否则同批两个fen会让中间那句从未露面=漏翻感）；
        当前句卡死超时 → 保险丝跳过（不受停留约束）"""
        now = time.time() if now is None else now
        fuse_sec = fuse_sec if fuse_sec is not None else self.fuse_sec
        d = self.disp
        stepped = False
        cur = self.slots.get(d, {})
        # 已到达的新译文优先占下行。上一句仍在上行，迟来的精修仍可原位补齐。
        # 只有下一句还没有译文时才留足阅读时间，连续爆发也保留最短停留。
        nxt = self.slots.get(d + 1, {})
        next_ready = nxt.get('zh_final') or nxt.get('zh_partial')
        zh_ready = cur.get('zh_final') or cur.get('zh_partial')
        if not movie and 'movie_pending' in cur:
            cur['zh_partial'] = cur.pop('movie_pending')
            cur.pop('retract_until', None)
        if movie and self._movie_hold(cur, next_ready, now):
            return
        dwell = self.min_dwell_sec if next_ready else self._dwell(cur)
        # An English-only successor would hide a revised final before the
        # viewer sees it. Still allow the fuses below to skip stalled slots.
        can_step = (next_ready or (not movie and zh_ready)
                    or any(k > d + 1 and (s.get('zh_partial') or s.get('zh_final'))
                           for k, s in self.slots.items()))
        if (cur.get('en_final') and can_step and nxt
                and now - self.last_roll >= dwell):
            d += 1
            stepped = True
        else:
            # 保险丝A：英文定格都没来且槽龄超限（fen丢失）→ 跳
            if (cur and not cur.get('en_final')
                    and now - cur.get('ts', now) > fuse_sec and (d + 1) in self.slots):
                d += 1
                stepped = True
            # 保险丝B：英文定格但中文迟迟不来（>zh_late，翻译链异常的最后兜底）→ 跳
            elif (cur.get('en_final') and not cur.get('zh_final')
                    and now - cur.get('fen_ts', now) > self.zh_late_sec
                    and (d + 1) in self.slots):
                d += 1
                stepped = True
        if stepped:
            self.last_roll = now
            if movie:
                # 本拍将直接绘制新槽，从现在计时而非下一次定时器回调。
                self._movie_hold(nxt, False, now)
        self.disp = d
        for k in [k for k in self.slots if k < d - 1]:
            del self.slots[k]

    def lines(self):
        """渲染四行：pe/pz=上一段（定格），ce/cz=当前段（流式 → 定格）"""
        cur = self.slots.get(self.disp, {})
        prev = self.slots.get(self.disp - 1, {})
        pe = prev.get('en_final', '')
        pz = prev.get('zh_final') or prev.get('zh_partial') or ''
        if pz and pz == pe:
            pe = ''   # 中文直通时藏英文行
        if cur.get('en_final'):
            # 已定格：当前段显示定格文本与精修。流式残句是上一拍的活文本——可能缺最后
            # 几个词、多带下一句的开头，或根本没来得及发（同拍连发的第 2 句起）；
            # 定格后还显示它就是残缺/重复/空行
            return {'ce': cur['en_final'],
                    'cz': cur.get('zh_final') or cur.get('zh_partial') or '',
                    'pe': pe, 'pz': pz}
        en_p = cur.get('en_partial', '')
        return {'ce': (en_p + ' …') if en_p else '',
                'cz': cur.get('zh_partial', ''),
                'pe': pe, 'pz': pz}
