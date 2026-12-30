"""悬浮字幕窗：单句观影 / 双语学习 / 两段译文。

交互设计：
- 默认整条鼠标穿透；右缘竖条（全高、微透明）可拖动/双击
- 双击右缘 → 可选中模式（薄纱变微蓝，可框选复制），再双击返回
- 显示层用 DisplaySlots（纯逻辑槽位模型），Poller 只做渲染
"""

import queue
import time

from .marquee import movie_page, tail_page

UI_CALLS = queue.Queue()   # 跨线程 UI 回调，主线程定时器统一执行


VIEW_MODES = (
    ('movie', '观影 · 仅本句译文'),
    ('study', '学习 · 双语对照'),
    ('translation', '优先显示译文 · 保留上句'),
)


def view_preference(config):
    """保留主动设置过的旧偏好。没有设置过的用户默认观影。"""
    mode = config.get('view_mode')
    if mode in (key for key, _ in VIEW_MODES):
        return mode
    if isinstance(config.get('translation_only'), bool):
        return 'translation' if config['translation_only'] else 'study'
    return 'movie'


def display_lines(lines, mode):
    """只改变可见内容，不动原始句槽，切换模式无需重识别或重翻。"""
    pe, pz, ce, cz = (lines[k] for k in ('pe', 'pz', 'ce', 'cz'))
    if mode == 'movie':
        # 新句识别通常比翻译先到，在新译文就绪前保持上一条。若翻译
        # 失败，管线会把带警告的原文放进 cz，仍然照常可读。
        text = cz or pz
        return dict(pe='', pz='', ce='正在翻译…' if ce and not text else '', cz=text)
    if mode == 'translation':
        return dict(pe='' if pz else pe, pz=pz, ce='' if cz else ce, cz=cz)
    if cz and ce.removesuffix(' …') == cz:
        ce = ''
    return dict(pe=pe, pz=pz, ce=ce, cz=cz)


def make_overlay(ui_q, args, slots):
    """创建悬浮窗。slots: livesub.slots.DisplaySlots 实例（显示状态机）"""
    import Quartz  # 为 PyObjC 注册 CALayer / CGColor
    from AppKit import (NSMakeRect, NSPanel, NSTextField, NSColor, NSFont, NSScreen,
                        NSWindow, NSView, NSSize, NSWindowStyleMaskBorderless,
                        NSWindowStyleMaskNonactivatingPanel,
                        NSWindowCollectionBehaviorCanJoinAllSpaces,
                        NSWindowCollectionBehaviorFullScreenAuxiliary,
                        NSFontAttributeName)
    from Foundation import NSObject, NSTimer, NSRunLoop, NSAttributedString

    class Overlay:
        pass
    ov = Overlay()
    ov.interactive = False
    if not getattr(args, 'view_mode', None):
        args.view_mode = view_preference(vars(args))

    screen = NSScreen.mainScreen().frame()
    w = min(float(args.width), screen.size.width - 32)
    # 四行：上段EN/上段ZH(两行换行) + 当前EN/当前ZH
    ROW_PE, ROW_PZ, ROW_CE, ROW_CZ = 17, 40, 21, args.font_size + 14
    # 行间距：底 12 / 中文↔英文 8 / 英文↔上一段 14（含分隔线）/ 上段内 7 / 顶 12
    hh_fixed = int(12 + ROW_CZ + 8 + ROW_CE + 14 + ROW_PZ + 7 + ROW_PE + 12)
    rect = NSMakeRect(screen.origin.x + (screen.size.width - w) / 2,
                      screen.origin.y + args.offset_y, w, hh_fixed)

    class SubtitlePanel(NSPanel):
        def canBecomeKeyWindow(self):
            return True   # 可选中模式要接收 ⌘C，无边框窗口默认不行

    class HandlePanel(NSPanel):
        def _pair(self):
            return self._ov.panel

        def mouseDown_(self, e):
            try:
                if e.clickCount() == 2:
                    self._ov.toggleInteractive()
                    return
                # 全局屏幕坐标锚点：窗口局部坐标随窗口移动漂移（不跟手根因）
                from AppKit import NSEvent
                self._drag = (NSEvent.mouseLocation(), self.frame().origin,
                              self._pair().frame().origin)
            except Exception as ex:
                print(f'[ui] 把手按下出错: {ex}', flush=True)

        def mouseDragged_(self, e):
            try:
                d = getattr(self, '_drag', None)
                if d is None:
                    return
                from AppKit import NSEvent
                (sx, sy), (ox, oy), (px, py) = d
                cur = NSEvent.mouseLocation()
                dx, dy = cur.x - sx, cur.y - sy
                self.setFrameOrigin_((ox + dx, oy + dy))
                self._pair().setFrameOrigin_((px + dx, py + dy))
            except Exception as ex:
                print(f'[ui] 把手拖动出错: {ex}', flush=True)

        def mouseUp_(self, e):
            self._drag = None

    def mkpanel(cls, r, bgalpha):
        mask = NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel
        p = cls.alloc().initWithContentRect_styleMask_backing_defer_(r, mask, 2, False)
        p.setLevel_(25)
        p.setCollectionBehavior_(
            NSWindowCollectionBehaviorCanJoinAllSpaces
            | NSWindowCollectionBehaviorFullScreenAuxiliary)
        p.setOpaque_(False)
        p.setBackgroundColor_(NSColor.colorWithCalibratedWhite_alpha_(0.0, bgalpha))
        p.setHasShadow_(True)
        p.setHidesOnDeactivate_(False)
        p.setBecomesKeyOnlyIfNeeded_(True)
        return p

    panel = mkpanel(SubtitlePanel, rect, 0.0)   # 窗口背景必须全透（方角矩形会露边）
    panel.setIgnoresMouseEvents_(True)
    # 纯透明方案（应用户要求去掉毛玻璃）：圆角罩 + 深色薄纱，背后内容清晰透出
    container = NSView.alloc().initWithFrame_(NSMakeRect(0, 0, w, hh_fixed))
    container.setWantsLayer_(True)
    container.layer().setCornerRadius_(14.0)
    container.layer().setMasksToBounds_(True)
    tint = NSView.alloc().initWithFrame_(NSMakeRect(0, 0, w, hh_fixed))
    tint.setWantsLayer_(True)
    tint.setBackgroundColor_(NSColor.colorWithCalibratedWhite_alpha_(0.0, args.opacity))
    container.addSubview_(tint)
    panel.setContentView_(container)
    cv = tint

    ov.fonts = {
        'pe': NSFont.systemFontOfSize_(12.5),
        'pz': NSFont.systemFontOfSize_(15),
        'ce': NSFont.systemFontOfSize_(13),
        'cz': NSFont.boldSystemFontOfSize_(args.font_size),
    }
    Y_CZ = 12
    Y_CE = Y_CZ + ROW_CZ + 8
    Y_PZ = Y_CE + ROW_CE + 14
    Y_PE = Y_PZ + ROW_PZ + 7

    def mklabel(kind, color):
        tf = (NSTextField.wrappingLabelWithString_('') if kind == 'cz'
              else NSTextField.labelWithString_(''))
        tf.setFont_(ov.fonts[kind])
        tf.setTextColor_(color)
        tf.setBackgroundColor_(NSColor.clearColor())
        tf.setAlignment_(0)  # 左对齐锚定：生长只在右侧
        tf.setSelectable_(True)
        tf.setLineBreakMode_(4)
        # 字幕描边：黑色细边（浅色背景可读性的经典解）
        tf.setWantsLayer_(True)
        tf.layer().setShadowColor_(NSColor.blackColor().CGColor())
        tf.layer().setShadowOpacity_(0.9)
        tf.layer().setShadowRadius_(1.3)
        tf.layer().setShadowOffset_(NSSize(0, 0))
        return tf

    def gray(a):
        return NSColor.colorWithCalibratedWhite_alpha_(a, 1.0)

    ov.labels = {
        'pe': mklabel('pe', gray(0.68)),
        'pz': mklabel('pz', gray(0.94)),
        'ce': mklabel('ce', gray(0.80)),
        'cz': mklabel('cz', NSColor.whiteColor()),
    }
    PX, PW = 20.0, w - 54
    ov.labels['cz'].setFrame_(NSMakeRect(PX, Y_CZ, PW, ROW_CZ))
    ov.labels['ce'].setFrame_(NSMakeRect(PX, Y_CE, PW, ROW_CE))
    ov.labels['pz'].setFrame_(NSMakeRect(PX, Y_PZ, PW, ROW_PZ))
    ov.labels['pe'].setFrame_(NSMakeRect(PX, Y_PE, PW, ROW_PE))
    for k in ('pe', 'pz', 'ce', 'cz'):
        cv.addSubview_(ov.labels[k])
    # 超长文本：流式行（ce/cz）尾随最新文字，定格行（pe/pz 及已定格的当前段）横向慢滚，不折行/省略
    # 发丝分隔线
    sep = NSView.alloc().initWithFrame_(NSMakeRect(PX, Y_PZ - 8.0, PW, 1))
    sep.setWantsLayer_(True)
    sep.setBackgroundColor_(NSColor.colorWithCalibratedWhite_alpha_(1.0, 0.10))
    cv.addSubview_(sep)
    # 右缘拖动竖条（全高，微透明才可命中；alpha=0 的窗口不参与命中测试）
    hw = 30.0
    hrect = NSMakeRect(rect.origin.x + w - hw, rect.origin.y, hw, hh_fixed)
    handle = mkpanel(HandlePanel, hrect, 0.06)
    handle.setHasShadow_(False)   # 透明小窗的投影=点击后出现的"边框"，去掉
    handle.setLevel_(26)          # 高于主面板：复制模式下主面板被点击置顶也盖不住它
    # 拖动条圆角化（与主面板圆角呼应，消灭右缘尖角）
    hcv = handle.contentView()
    hcv.setWantsLayer_(True)
    hcv.layer().setCornerRadius_(14.0)
    hcv.layer().setMasksToBounds_(True)
    # 纯几何竖向胶囊（字体符号小尺寸渲染必丑，画出来的才干净）
    grip = NSView.alloc().initWithFrame_(NSMakeRect((hw - 4) / 2, (hh_fixed - 40) / 2, 4, 40))
    grip.setWantsLayer_(True)
    grip.setBackgroundColor_(NSColor.colorWithCalibratedWhite_alpha_(1.0, 0.28))
    grip.layer().setCornerRadius_(2.0)
    hcv.addSubview_(grip)
    ov.panel, ov.handle, ov.tint_view = panel, handle, tint
    handle._ov = ov

    ov._bg = NSColor.colorWithCalibratedWhite_alpha_(0.0, args.opacity)
    ov._tint = NSColor.colorWithCalibratedRed_green_blue_alpha_(0.05, 0.13, 0.30, args.opacity + 0.03)

    ov._layout = None
    ov._movie_text = None

    def layout(mode, multiline=False):
        compact = mode == 'movie'
        if ov._layout == (compact, multiline):
            return
        ov._layout = (compact, multiline)
        # 观影只占一行，长句可展开到两行。保留底边坐标和手动拖动的位置。
        row_height = ROW_CZ * (2 if multiline else 1)
        height = Y_CZ + row_height + 12 if compact else hh_fixed
        origin = panel.frame().origin
        panel.setFrame_display_(NSMakeRect(origin.x, origin.y, w, height), False)
        tint.setFrame_(NSMakeRect(0, 0, w, height))
        handle.setFrame_display_(NSMakeRect(origin.x + w - hw, origin.y, hw, height), False)
        grip.setFrameOrigin_(((hw - 4) / 2, (height - 40) / 2))
        sep.setHidden_(compact)
        for k in ('pe', 'pz'):
            ov.labels[k].setHidden_(compact)
        # 观影模式的 ce 仅承载状态提示，和译文不会同时出现。
        y = (height - ROW_CE) / 2 if compact else Y_CE
        ov.labels['ce'].setFrame_(NSMakeRect(PX, y, PW, ROW_CE))
        current = ov.labels['cz']
        current.setFrame_(NSMakeRect(PX, Y_CZ, PW, row_height))
        current.setMaximumNumberOfLines_(2 if multiline else 1)
        current.setLineBreakMode_(1 if multiline else 4)
        ov._mq.clear()

    def toggleInteractive():
        try:
            ov.interactive = not ov.interactive
            panel.setIgnoresMouseEvents_(not ov.interactive)
            # 只改容器内薄纱（圆角内）；窗口背景是方角矩形绝不能动
            if ov.interactive:
                panel.makeKeyAndOrderFront_(None)   # 接管键盘（非激活=不抢别的App焦点）
                ov.tint_view.setBackgroundColor_(ov._tint)
                if not ov._layout[0]:
                    ov.labels['ce'].setStringValue_('✏️ 可选中模式：拖选文字 ⌘C 复制（双击字幕条右缘返回）')
            else:
                panel.setBecomesKeyOnlyIfNeeded_(True)
                panel.orderFrontRegardless()   # 退键盘，仍悬浮
                ov.tint_view.setBackgroundColor_(ov._bg)
        except Exception as e:
            print(f'[ui] 切换模式出错: {e}', flush=True)
    ov.toggleInteractive = toggleInteractive

    def show():
        # 不把上次会话最后一句闪到本次预览或直播上。
        show_state('')
        panel.orderFrontRegardless()
        handle.orderFrontRegardless()

    def hide():
        if ov.interactive:
            toggleInteractive()
        panel.orderOut_(None)
        handle.orderOut_(None)
    ov.show, ov.hide = show, hide

    def text_w(s, font):
        a = NSAttributedString.alloc().initWithString_attributes_(
            s or ' ', {NSFontAttributeName: font})
        return float(a.size().width)

    ov._mq = {}   # 行窗口状态：慢滚 {text, band, idx, fit} / 尾随 {text, start, follow}

    def render_line(k, text, follow=False):
        """单行渲染：不超宽直接显示；超宽 → 当前段（follow=True）尾随最新文字、按词翻页，
        上一段横向慢滚（从句首读起）。文本更新自动重置"""
        lab = ov.labels[k]
        avail = PW - 10
        if not text or text_w(text, ov.fonts[k]) <= avail:
            ov._mq.pop(k, None)
            lab.setStringValue_(text)
            return
        st = ov._mq.setdefault(k, {})
        if follow:
            # 当前段尾随：窗口必须含最新文字。固定速度滚动追不上语速（240wpm≈24字符/秒，
            # 跑马灯 6.7），长段说到后半可视窗口就再也看不到新词
            grew = bool(st.get('follow')) and text.startswith(st.get('text', ''))
            start = tail_page(text, avail, lambda s: text_w(s, ov.fonts[k]),
                              st.get('start', 0) if grew else 0)
            st.clear()
            st.update(text=text, start=start, follow=True)
            lab.setStringValue_(text[start:])
            return
        if st.get('follow'):
            st.clear()   # 这一行换了职责（当前段滚上去成了上一段）：从头慢滚
        # Keep the study-mode scrolling speed independent of caption polling.
        now = time.monotonic()
        if st.get('text') == text and now < st.get('next_scroll', 0):
            return
        st['next_scroll'] = now + .065
        if st.get('text') != text:
            old = st.get('text', '')
            if old and text.startswith(old):
                # 同一句尾部生长（流式）：保留滚动位置继续右移，绝不弹回句首
                st.update(text=text, band=text + '　', fit=None)
            else:
                st.update(text=text, band=text + '　', idx=0, fit=None)
        if not st.get('fit'):
            w, fit, f = 0.0, 0, ov.fonts[k]
            for ch in st['band']:
                cw = text_w(ch, f)
                if w + cw > avail:
                    break
                w += cw
                fit += 1
            st['fit'] = max(fit, 4)
        # 单程滚动：滚到文本末尾即停（字幕/歌词语义），不循环——循环是股票条的事
        band = st['band']
        f = ov.fonts[k]
        i = max(0, min(st['idx'], len(band) - st['fit']))
        # 窗口按整段实测收紧：fit 是逐字宽度累加估的，对中文等回退字体偏小
        # （实测 45 字逐字和 901pt、整段实际 934pt），照它取窗口会被标签截尾成"…"，
        # 最新文字反而看不到
        while st['fit'] > 4 and text_w(band[i:i + st['fit']], f) > avail:
            st['fit'] -= 1
            i = max(0, min(i, len(band) - st['fit']))
        max_i = max(0, len(band) - st['fit'])
        lab.setStringValue_(band[i:i + st['fit']])
        # 停稳时 idx 不再上涨——之后文本尾部再生长可从当前位置继续滚出新增
        st['idx'] = i + 1 if i < max_i else i

    ov._state_hold_until = 0.0

    def show_state(text):
        """状态提示（加载进度/启动失败/语言切换）按阅读时间停留：字数÷阅读速度+眼球跳转，
        与字幕停留同一套人体常数。旧版只跳过当拍渲染，0.15s 后就被空槽覆盖——一闪即逝"""
        ov._movie_text = None
        layout(args.view_mode)
        for k in ('pe', 'pz', 'ce', 'cz'):
            ov.labels[k].setStringValue_('')
        ov.labels['ce'].setStringValue_(text)
        n = len([c for c in text if not c.isspace()])
        ov._state_hold_until = (float('inf') if not text.startswith('🌐')
                                else time.time() + n / slots.READ_CPS + slots.DWELL_EYE)

    def render_captions():
        mode = args.view_mode
        ln = display_lines(slots.lines(), mode)
        if mode == 'movie':
            # 同一译文不反复调用 AppKit 测宽、布局，尤其在停顿期间。
            if ov._movie_text == (ln['ce'], ln['cz']):
                return
            page = movie_page(ln['cz'], PW - 10, lambda part: text_w(part, ov.fonts['cz']))
            layout(mode, '\n' in page)
            ov.labels['cz'].setStringValue_(page)
            ov._movie_text = (ln['ce'], ln['cz'])
        else:
            ov._movie_text = None
            layout(mode)
            render_line('cz', ln['cz'], follow=True)
        render_line('ce', ln['ce'], follow=True)
        render_line('pe', ln['pe'])
        render_line('pz', ln['pz'])

    class Poller(NSObject):
        def call_(self, _):
            got_state = False
            try:
                while True:
                    kind, o, t, seq = ui_q.get_nowait()
                    if kind in ('state', 'state_soft'):
                        # 只有会话边界('state')才清槽复位；语言切换('state_soft')不清——
                        # 清了会 disp=1 而 _sseq 继续 43 → 链不过去 → 永久空白
                        if kind == 'state':
                            slots.state_reset()
                        show_state(o)
                        got_state = True
                    else:
                        if kind in ('pen', 'fen', 'pzh', 'fzh'):
                            ov._state_hold_until = 0
                            got_state = False
                        slots.feed(kind, seq, o, t)
            except queue.Empty:
                pass
            except Exception as e:
                print(f'[ui] 上屏异常: {type(e).__name__}: {e}', flush=True)
            # 状态提示的阅读时间内不渲染（事件照常入槽，期满一次性追上）
            if (not got_state and time.time() >= ov._state_hold_until
                    and not getattr(ov, 'interactive', False)):
                slots.advance(movie=args.view_mode == 'movie')
                try:
                    render_captions()
                except Exception as e:
                    print(f'[ui] render: {e}', flush=True)
            # 跨线程 UI 回调
            try:
                while True:
                    fn = UI_CALLS.get_nowait()
                    try:
                        fn()
                    except Exception as e:
                        print(f'[ui] 主线程回调出错: {e}', flush=True)
            except queue.Empty:
                pass

    poller = Poller.alloc().init()
    timer = NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
        0.04, poller, 'call:', None, True)
    NSRunLoop.currentRunLoop().addTimer_forMode_(timer, 'kCFRunLoopCommonModes')
    return ov
