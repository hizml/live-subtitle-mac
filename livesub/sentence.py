"""文本驱动断句（纯逻辑，无 IO——本模块必须可单测）

架构决策：不按秒硬切音频，靠识别文本的句末标点决定句子边界。
业界标准（whisper-streaming/LocalAgreement、Google 流式 ASR 同路）。

实测迭代出的三铁律：
1. 标点不参与一致性比较：ASR 最常见的振荡是标点风格翻转（，↔、、句号↔逗号），
   字符/词硬比会把公共前缀打塌到差异点——流式显示冻死在句头（12 秒长句全程
   只显示前几字的实测根因）。词元 = 连续 ASCII 字母数字串 / 单个 CJK 等文字字符，
   一致性只比词元序列，标点随当前拍原文保留。
2. 句末边界要"存活验证"：句末标点必须在当前拍与上一拍的同一位置都出现才许发射。
   单拍瞬态句号（说话人换气被 ASR 误标句号，如"拉不。"）不许剁句——
   用户原则：不许生硬截断。
3. 流式残余用活文本（当拍假设从发射边界切到尾）：新词当拍上屏跟手，允许 ASR
   自我修正；判停/收敛用落定残余（两拍一致部分）——文字停止生长=说完，与安静无关。
"""

from .boundary import is_internal_period

# 句末标点集合
_SENT_END_CH = frozenset('.!?。！？；;')


def _is_word_char(ch):
    return ch == '_' or ch.isalnum()


def _tokenize(text):
    """→ (tokens, starts, runs, trailing)
    tokens: 词元列表（ASCII 字母数字连续串=1词元；CJK等非ASCII文字=每字1词元）
    starts[i]: 词元 i 的原文起始位置
    runs[i]: 词元 i 之前的非词元串（标点/空白）；runs[0]=前导串
    trailing: 末词元之后的剩余串
    """
    tokens, starts, runs = [], [], []
    i, n = 0, len(text)
    run_start = 0
    while i < n:
        ch = text[i]
        if _is_word_char(ch):
            if ch.isascii():            # ASCII 字母数字连续串合并为一个词元
                j = i + 1
                while j < n and text[j].isascii() and _is_word_char(text[j]):
                    j += 1
            else:                       # CJK/其他文字：单字一词元（中文细粒度对齐）
                j = i + 1
            tokens.append(text[i:j])
            starts.append(i)
            runs.append(text[run_start:i])
            run_start = j
            i = j
        else:
            i += 1
    return tokens, starts, runs, text[run_start:]


def _lower(tokens):
    """比较用小写形：ASR 常翻转句首大小写（breath→Breath），大小写敏感的
    一致性比较会把前缀打塌"""
    return [t.lower() for t in tokens]


class SentenceMachine:
    """LocalAgreement（词元级，标点免疫）+ 句界存活验证。

    feed(本拍ASR假设) → (可发射句列表, 流式残余(活文本), 落定残余(两拍一致部分))

    一致区 = 当前拍与上一拍假设的词元公共前缀（每拍重算，不做化石累积——
    ASR 自我修正时前缀允许缩回发射边界，重复词/断字由此根除）。
    发射边界 anchor = 已发射词元数；一切切片从 anchor 起算，已发射内容不再上屏。
    """

    def __init__(self):
        self.prev_hyp = ''
        self.anchor = 0            # 已发射词元数（发射边界位置）
        self._view = None          # 最近一拍视图（None=尚无内容）
        self._last_k = 0           # 最近一拍一致区长度（空拍沿用以判停）
        self.done_tail = []        # 已发射内容末尾≤8词元（锚点对齐校验用）

    # ─── 视图与判定 ───
    @staticmethod
    def _view_of(hyp):
        tokens, starts, runs, trailing = _tokenize(hyp)
        return {'hyp': hyp, 'tokens': tokens, 'starts': starts,
                'runs': runs, 'trailing': trailing, 'ltoks': _lower(tokens)}

    @staticmethod
    def _agree(cur, prev):
        if prev is None:
            return 0
        ct, pt = cur['ltoks'], prev['ltoks']
        k = 0
        while k < len(ct) and k < len(pt) and ct[k] == pt[k]:
            k += 1
        return k

    def _end_at(self, v, p):
        """位置 p（=已过 p 个词元）处是否句末边界；p==len(tokens) 看 trailing。
        数字保护：3.14 的 '.' 不算句末。"""
        if v is None or p > len(v['tokens']):
            return False
        run = v['runs'][p] if p < len(v['tokens']) else v['trailing']
        if not any(c in _SENT_END_CH for c in run):
            return False
        return not is_internal_period(v, p)

    # ─── 切片 ───
    def _tail_live(self, v):
        """流式残余：发射边界之后的当拍活文本（含未一致尾巴）"""
        if v is None or self.anchor >= len(v['tokens']):
            return ''
        return v['hyp'][v['starts'][self.anchor]:].strip()

    def _tail_agreed(self, v, k):
        """落定残余：anchor→一致区 的原文切片（含第 k 词元前紧邻标点）"""
        if v is None or k <= self.anchor or self.anchor >= len(v['tokens']):
            return ''
        start = v['starts'][self.anchor]
        end = v['starts'][k] if k < len(v['tokens']) else len(v['hyp'])
        return v['hyp'][start:end].strip()

    def _slice_sent(self, v, a, b):
        """句 a→b 的原文切片（含句末标点，不含下一词元）"""
        start = v['starts'][a] if a < len(v['starts']) else len(v['hyp'])
        end = v['starts'][b] if b < len(v['starts']) else len(v['hyp'])
        return v['hyp'][start:end].strip()

    def _realign(self, cur):
        """锚点校验：ASR 改写已发射区域（历史里增删改一个词）会让其后所有词元
        位置漂移——按旧位置切片就会重复词/丢词（'We'丢字、'I don't know'重发
        的实测根因之二）。用已发射尾串在锚点±6词元邻域就近重定位；尾串逐级
        缩短容忍更早的词被改写；全部失配才保持原位（位置近似仍最可信）。"""
        if self.anchor == 0 or not self.done_tail:
            return
        # 原锚点仍是句界时，不跨界借用下句的同名词或同一串汉字。
        if self._end_at(cur, self.anchor):
            return
        ltoks = cur['ltoks']
        for n in range(len(self.done_tail), 0, -1):
            tail = self.done_tail[-n:]
            for delta in (0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6):
                end = self.anchor + delta
                if end - n < 0 or end > len(ltoks):
                    continue
                if ltoks[end - n:end] == tail:
                    self.anchor = end
                    return

    # ─── 主入口 ───
    def feed(self, hyp, *, allow_trailing=True):
        if not hyp:
            # 空拍（静音门关闭/识别空转）：状态冻结，残余照旧供判停
            if self._view is None:
                return [], '', ''
            return [], self._tail_live(self._view), self._tail_agreed(self._view, self._last_k)
        cur = self._view_of(hyp)
        prev = self._view
        k = self._agree(cur, prev)
        self._last_k = k
        self._realign(cur)
        out = []
        b = self.anchor
        while b < k:
            # 一致区内找下一个句末边界；要求双拍存活（瞬态句号不许剁句），
            # 第一个未存活处停住（后面的边界等它稳了再连发）
            nb = None
            # ASR 即便在半句话后也常连续补上句号。仍可立即预览，但只有听见
            # 后文或确认停顿，才可把英文窗尾写入不可撤回的识别前缀。
            limit = k if allow_trailing else min(k, len(cur['tokens']) - 1)
            for p in range(b + 1, limit + 1):
                if self._end_at(cur, p):
                    nb = p
                    break
            if nb is None or not self._end_at(prev, nb):
                break
            out.append(self._slice_sent(cur, self.anchor, nb))
            self.anchor = nb
            b = nb
        self.done_tail = cur['ltoks'][max(0, self.anchor - 8):self.anchor]
        self._view = cur
        self.prev_hyp = hyp
        return out, self._tail_live(cur), self._tail_agreed(cur, k)

    def preview(self):
        """临时字幕只译到第一个候选句界，未确认的标点不改变发射位置。"""
        v = self._view
        if v is None:
            return ''
        for end in range(self.anchor + 1, len(v['tokens'])):
            if self._end_at(v, end):
                return self._slice_sent(v, self.anchor, end)
        return self._tail_live(v)

    def committed_prefix(self):
        """仅复用两拍确认、已经显示为整句的部分。未定稿内容仍允许改写。"""
        if not self.anchor or not self._view or self.anchor > self._last_k:
            return ''
        return self._slice_sent(self._view, 0, self.anchor)

    def reset(self):
        self.prev_hyp = ''
        self.anchor = 0
        self._view = None
        self._last_k = 0
        self.done_tail = []

    def flush_all(self):
        """断句兜底收割：未发射文本按活文本整段收割（含未一致尾巴，一句不丢；
        纯活文本无拼接化石——'Breath Breath'式重复词根除）。收割后复位。"""
        frag = self._tail_live(self._view)
        self.reset()
        return [frag] if frag else []


def is_mostly_cjk(text):
    if not text:
        return False
    cjk = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
    return cjk / max(len([c for c in text if not c.isspace()]), 1) > 0.6
