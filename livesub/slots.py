"""显示槽位模型（纯逻辑，无 AppKit——本模块必须可单测）

每句话一个槽（en/zh 的流式与定格各字段），显示推进只看"当前句是否定格"。
消息只写自己的槽 → 早到晚到各安其位，竞态在结构上不可能。
"""

import time


class DisplaySlots:
    # 停留时长自动推导的人体常数（非系统拍脑门数）：
    # 中文字幕舒适阅读 ~7字/s；眼球跳到新句 ~0.4s；上界防长句霸屏
    READ_CPS = 7.0
    DWELL_EYE = 0.4
    DWELL_CAP = 2.5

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
                s['ts'] = time.time()
                s['zh_final' if kind == 'fzh' else 'zh_partial'] = t
            return
        s = self.slots.setdefault(seq, {})
        s['ts'] = time.time()
        if kind == 'pen':
            if s.get('gen') != t:
                s.pop('zh_partial', None)
            s['en_partial'] = o
            s['gen'] = t
        elif kind == 'fen':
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

    def _movie_hold(self, cur, next_ready, now):
        """观影没有上一句栏。停留从第一次可见开始，不能从入队时间开始。"""
        zh = cur.get('zh_final') or cur.get('zh_partial')
        if cur.get('en_final') and next_ready and not cur.get('zh_final'):
            # A visible partial may lack the last few words. Give the final
            # the same bounded chance as a line without any translation.
            since = cur.setdefault('movie_wait', now)
            if now - since < min(self.min_dwell_sec, self.zh_late_sec):
                return True
        if zh:
            first = cur.setdefault('movie_since', now)
            # 同一槽的跟译更新不重启计时。定稿与屏上跟译有差异时只多留一次。
            if (cur.get('zh_final') and not cur.get('movie_final')
                    and cur.get('movie_text', '').strip().rstrip('。．.') != zh.strip().rstrip('。．.')):
                first = cur['movie_since'] = now
            cur['movie_final'] = bool(cur.get('zh_final'))
            cur['movie_text'] = zh
            return now - first < self.min_dwell_sec
        return False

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
        if movie and self._movie_hold(cur, next_ready, now):
            return
        dwell = self.min_dwell_sec if next_ready else self._dwell(cur)
        if (cur.get('en_final') and (zh_ready or next_ready) and nxt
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
