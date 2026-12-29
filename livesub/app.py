"""应用入口：菜单栏模式 / 命令行悬浮窗 / 纯终端"""

import argparse
import os
import queue
import subprocess
import sys
import threading
import time

from .config import APP_SUPPORT, load_config, save_config
from . import setup_ui
from .models import LITE_MT, download_models, required_models
from .overlay import UI_CALLS, make_overlay
from .pipeline import Pipeline
from .slots import DisplaySlots

LANGS = [  # (菜单显示, prompt 用语言名) —— 源语言自动识别，只选目标
    ('中文', 'Chinese'),
    ('English', 'English'),
    ('日本語', 'Japanese'),
    ('한국어', 'Korean'),
    ('Français', 'French'),
    ('Deutsch', 'German'),
    ('Español', 'Spanish'),
    ('Русский', 'Russian'),
]

_PIPE = None


def _is_subtitle_process(pid):
    """锁里的 pid 还活着，不等于还是我们：macOS 的 pid 会回绕复用，陈旧锁撞上别的
    进程会让 App 误判"已有实例"直接退出。命令行里确实是我们自己才算数"""
    try:
        r = subprocess.run(['ps', '-p', str(pid), '-o', 'command='],
                           capture_output=True, text=True, timeout=5)
    except Exception:
        return True   # 查不到就保守当作在运行
    return 'subtitle.py' in r.stdout or 'LiveSubtitle' in r.stdout


def _single_instance_guard():
    """单实例锁：双开=双悬浮窗叠加+FIFO抢读，全是事故"""
    import atexit
    lock = os.path.join(APP_SUPPORT, 'app.lock')
    os.makedirs(os.path.dirname(lock), exist_ok=True)
    try:
        pid = int(open(lock).read().strip())
        os.kill(pid, 0)
        if _is_subtitle_process(pid):
            print(f'[guard] 已有实例(pid {pid})在运行，本次启动退出', flush=True)
            sys.exit(0)
        print(f'[guard] 陈旧锁（pid {pid} 已被其它进程复用），忽略', flush=True)
    except (ValueError, ProcessLookupError, FileNotFoundError, PermissionError):
        pass
    open(lock, 'w').write(str(os.getpid()))
    atexit.register(lambda: os.path.exists(lock) and os.unlink(lock))


def run_menubar(args):
    from AppKit import (NSApplication, NSMenu, NSMenuItem, NSImage, NSStatusBar,
                        NSVariableStatusItemLength)
    from Foundation import NSObject
    import objc
    from PyObjCTools import AppHelper

    _single_instance_guard()
    ui_q = queue.Queue()
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(1)  # accessory：不占 Dock，只住菜单栏

    # LSUIElement 无主菜单 → ⌘C/⌘A 无命令可路由（可选中模式复制不了的根因）
    from AppKit import NSMenu, NSMenuItem
    edit = NSMenu.alloc().initWithTitle_('编辑')
    for title, action, key in [('复制', 'copy:', 'c'),
                               ('全选', 'selectAll:', 'a'),
                               ('粘贴', 'paste:', 'v')]:
        mi = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(title, action, key)
        edit.addItem_(mi)
    main = NSMenu.alloc().initWithTitle_('')
    main_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_('', None, '')
    main.setSubmenu_forItem_(NSMenu.alloc().initWithTitle_('App'), main_item)
    main.addItem_(main_item)
    edit_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_('编辑', None, '')
    main.setSubmenu_forItem_(edit, edit_item)
    main.addItem_(edit_item)
    app.setMainMenu_(main)

    class AppDelegate(NSObject):
        def applicationDidFinishLaunching_(self, _):
            item = NSImage.imageWithSystemSymbolName_accessibilityDescription_(
                'captions.bubble', None)
            statusItem = NSStatusBar.systemStatusBar().statusItemWithLength_(
                NSVariableStatusItemLength)
            btn = statusItem.button()
            if item is not None:
                btn.setImage_(item)
            else:
                btn.setTitle_('字幕')
            self._statusItem = statusItem
            btn.setToolTip_('实时字幕 · 连接系统音频并翻译')
            self._preview = False
            self._downloading = False

            global _PIPE
            if _PIPE is None:
                _PIPE = Pipeline(args, ui_q)
            _PIPE.on_failure = lambda: UI_CALLS.put(self.applyRunningState)
            _PIPE.on_translation_error = lambda failed: UI_CALLS.put(
                lambda: self._translation_status(failed))
            args.translation_only = bool(load_config().get('translation_only'))
            self._slots = DisplaySlots(fuse_sec=_PIPE.T.slot_fuse_sec,
                                       zh_late_sec=_PIPE.T.zh_late_sec)
            self._overlay = make_overlay(ui_q, args, self._slots)

            menu = NSMenu.alloc().init()
            menu.setAutoenablesItems_(False)
            self._title = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                '实时字幕（未启动）', None, '')
            self._title.setEnabled_(False)
            menu.addItem_(self._title)
            menu.addItem_(NSMenuItem.separatorItem())
            self._toggle = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                '开始字幕', 'toggle:', '')
            self._toggle.setTarget_(self)
            menu.addItem_(self._toggle)
            menu.addItem_(NSMenuItem.separatorItem())

            def command(label, action):
                it = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(label, action, '')
                it.setTarget_(self)
                menu.addItem_(it)
                return it

            self._preview_item = command('预览字幕', 'preview:')
            self._translation_item = command('优先显示译文', 'translationOnly:')
            self._translation_item.setState_(int(args.translation_only))
            menu.addItem_(NSMenuItem.separatorItem())
            # 翻译方式
            m = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_('翻译方式', None, '')
            sub = NSMenu.alloc().init()
            self._ways = {}
            for title, tagv in [('本地实时 · 2B（推荐）', 2),
                                ('本地轻量 · Hy-MT3 1.8B（试用）', 4),
                                ('本地精修 · 9B + 2B（约 23 GB 内存）', 1),
                                ('配置 API 翻译…', 3)]:
                it = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(title, 'pickWay:', '')
                it.setTarget_(self)
                it.setTag_(tagv)
                sub.addItem_(it)
                self._ways[tagv] = it
            m.setSubmenu_(sub)
            menu.addItem_(m)

            # 翻译目标语言（实时切换）
            li = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                '翻译到（源语言自动识别）', None, '')
            lsub = NSMenu.alloc().init()
            self._langs = []
            for i, (disp, name) in enumerate(LANGS):
                lm = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(disp, 'pickLang:', '')
                lm.setTarget_(self)
                lm.setTag_(i)
                lsub.addItem_(lm)
                self._langs.append(lm)
            li.setSubmenu_(lsub)
            menu.addItem_(li)
            menu.addItem_(NSMenuItem.separatorItem())
            self._guide_item = command('使用指南与模型…', 'guide:')
            command('系统音频权限…', 'permissions:')
            menu.addItem_(NSMenuItem.separatorItem())
            q = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_('退出', 'quitApp:', 'q')
            q.setTarget_(self)
            menu.addItem_(q)
            statusItem.setMenu_(menu)

            self._refresh_way_marks()
            self._refresh_lang_marks()
            if args.autostart:
                self.start_pipeline()
            elif not load_config().get('guide_seen'):
                AppHelper.callAfter(self.guide_, None)

        # ── 菜单动作 ──
        @objc.python_method
        def _busy(self):
            return self._downloading or _PIPE.loading

        def guide_(self, _):
            if self._busy() or _PIPE.running:
                return
            missing = required_models(args)
            panel, picker = setup_ui.make_guide(args, missing, LANGS)
            choice = setup_ui.present(panel)
            prefs = load_config()
            prefs['guide_seen'] = True
            if choice == 0:
                args.to = LANGS[picker.indexOfSelectedItem()][1]
                prefs['to'] = args.to
                self._refresh_lang_marks()
            save_config(prefs)
            if choice == 0:
                self.start_pipeline(approved=missing)
            elif choice == 1 and not self._preview:
                self.preview_(None)

        def permissions_(self, _):
            setup_ui.open_permissions()

        def translationOnly_(self, _):
            args.translation_only = not args.translation_only
            self._translation_item.setState_(int(args.translation_only))
            save_config(dict(load_config(), translation_only=args.translation_only))

        def preview_(self, _):
            if _PIPE.running or self._busy():
                return
            self._preview = not self._preview
            if self._preview:
                self._overlay.show()
                self._preview_item.setTitle_('关闭预览')
                self._title.setTitle_('预览中 · 未采集声音')
                ui_q.put(('state', '', '', 0))
                ui_q.put(('fen', 'Preview  ·  Drag the handle on the right.', '', 1))
                ui_q.put(('fzh', '', '字幕预览  ·  拖动右侧竖条可以移动字幕', 1))
                ui_q.put(('pen', 'The next train is arriving at platform two.', 0, 2))
                ui_q.put(('pzh', 0, '下一班列车即将停靠二号站台。', 2))
            else:
                self._preview_item.setTitle_('预览字幕')
                self._overlay.hide()
                self._title.setTitle_('实时字幕（未启动）')

        def toggle_(self, _):
            if _PIPE.running:
                _PIPE.stop()
                self.applyRunningState()
            elif not self._busy():
                self.start_pipeline()

        @objc.python_method
        def start_pipeline(self, approved=None):
            if self._busy() or _PIPE.running:
                return
            missing = required_models(args)
            if missing and missing != approved and not setup_ui.confirm_download(missing):
                return
            if self._preview:
                self.preview_(None)
            self._toggle.setEnabled_(False)
            self._guide_item.setEnabled_(False)
            self._preview_item.setEnabled_(False)
            self._overlay.show()
            if missing:
                self._downloading = True
                self._toggle.setTitle_('下载模型中…')
                self._title.setTitle_('正在准备模型')
                _PIPE.state('正在连接 Hugging Face…')

                def install():
                    try:
                        download_models(missing, _PIPE.state)
                    except Exception as exc:
                        UI_CALLS.put(lambda message=str(exc): self._installed(message))
                    else:
                        UI_CALLS.put(lambda: self._installed(''))
                threading.Thread(target=install, daemon=True).start()
            else:
                self._installed('')

        @objc.python_method
        def _installed(self, error):
            self._downloading = False
            if error:
                _PIPE.last_error = error
                self.applyRunningState()
                return
            self._title.setTitle_('正在连接…')
            self._toggle.setTitle_('加载中…')
            _PIPE.start_async(on_done=lambda: UI_CALLS.put(self.applyRunningState))

        @objc.python_method
        def _translation_status(self, failed):
            if not _PIPE.running:
                return
            if failed:
                detail = '请检查接口地址、模型和密钥' if args.mt_engine == 'api' else '请检查本地模型'
                self._title.setTitle_('暂时显示原文 · ' + detail)
            else:
                self._title.setTitle_('系统音频 · ' + ('API 翻译' if args.mt_engine == 'api' else '本地翻译'))

        def applyRunningState(self):
            self._toggle.setEnabled_(True)
            self._guide_item.setEnabled_(not _PIPE.running)
            self._preview_item.setEnabled_(not _PIPE.running)
            if _PIPE.running:
                self._toggle.setTitle_('停止字幕')
                self._translation_status(False)
            else:
                self._overlay.hide()
                self._toggle.setTitle_('开始字幕')
                self._title.setTitle_('实时字幕（已停止）')
                if _PIPE.last_error:
                    message, _PIPE.last_error = _PIPE.last_error, ''
                    AppHelper.callAfter(setup_ui.show_error, message)

        def pickWay_(self, sender):
            if self._busy():
                return
            t = sender.tag()
            engine = 'api' if t == 3 else 'local'
            needs = None
            mt = {1: '9B', 4: LITE_MT}.get(t, '2B')
            if engine == 'api':
                credentials = setup_ui.request_api(args)
                if not credentials:
                    return
            elif args.mt_engine == engine and args.mt == mt:
                return
            else:
                from types import SimpleNamespace
                needs = required_models(SimpleNamespace(mt=mt, asr=args.asr, mt_engine=engine))
                if _PIPE.running and needs and not setup_ui.confirm_download(needs):
                    return
            was = _PIPE.switch_way(engine, mt)
            if engine == 'api':
                args.api_base, args.api_model, args.api_key = credentials
            self._refresh_way_marks()
            if was:
                self.start_pipeline(approved=needs)

        def _refresh_way_marks(self):
            on, off = 1, 0
            eng = getattr(_PIPE.args, 'mt_engine', 'local')
            mt = getattr(_PIPE.args, 'mt', '9B')
            self._ways[1].setState_(on if (eng == 'local' and mt == '9B') else off)
            self._ways[2].setState_(on if (eng == 'local' and mt == '2B') else off)
            self._ways[3].setState_(on if eng == 'api' else off)
            self._ways[4].setState_(on if (eng == 'local' and mt == LITE_MT) else off)

        def pickLang_(self, sender):
            disp, name = LANGS[sender.tag()]
            if _PIPE is not None and not self._busy():
                if _PIPE.args.to == name:
                    return
                _PIPE.change_target(name)
                save_config(dict(load_config(), to=name))
                if _PIPE.running:
                    _PIPE.ui_q.put(('state_soft', f'🌐 翻译目标：{disp}', '', 0))
                print(f'[lang] 目标语言切换为 {disp} ({name})', flush=True)
            self._refresh_lang_marks()

        def _refresh_lang_marks(self):
            on, off = 1, 0
            to = getattr(_PIPE.args, 'to', 'Chinese') if _PIPE else 'Chinese'
            for i, lm in enumerate(self._langs):
                lm.setState_(on if LANGS[i][1] == to else off)

        def quitApp_(self, _):
            if _PIPE is not None:
                if _PIPE.running:
                    _PIPE.stop()
                elif _PIPE.loading:
                    _PIPE._remove_capture_agent()
            app.terminate_(None)

    delegate = AppDelegate.alloc().init()
    app.setDelegate_(delegate)
    print('[menubar] 实时字幕已启动', flush=True)
    AppHelper.runEventLoop()


def run_overlay_mode(args):
    _single_instance_guard()
    ui_q = queue.Queue()
    slots = DisplaySlots()
    overlay = make_overlay(ui_q, args, slots)
    overlay.show()
    print('[ui] 悬浮字幕窗已显示（默认鼠标穿透；右缘可拖动；双击右缘切换可选中复制）', flush=True)
    pipe = Pipeline(args, ui_q)
    pipe.start_async()
    from PyObjCTools import AppHelper
    try:
        AppHelper.runConsoleEventLoop(installInterrupt=True)
    except KeyboardInterrupt:
        pipe.stop()


def run_headless(args):
    _single_instance_guard()
    ui_q = queue.Queue()

    def printer():
        while True:
            kind, o, t, seq = ui_q.get()
            if kind == 'fen':
                print(f'\nEN: {o}', flush=True)
            elif kind == 'fzh':
                # 译文统一在 t 位（英文在 o 位），与显示层 slots.feed 同一约定
                print(f'ZH: {t}', flush=True)
    threading.Thread(target=printer, daemon=True).start()
    pipe = Pipeline(args, ui_q)
    pipe._start_sync(None)
    if not pipe.running:
        raise SystemExit(pipe.last_error or '字幕未能启动')
    try:
        while pipe.running:
            time.sleep(1)
    except KeyboardInterrupt:
        pipe.stop()


def main():
    ap = argparse.ArgumentParser(description='实时字幕翻译（本地）')
    ap.add_argument('--menubar', action='store_true', help='菜单栏 App 模式（打包双击）')
    ap.add_argument('--autostart', action='store_true', help='启动即开始监听')
    ap.add_argument('--mt', default=None, help='本地翻译模型：9B / 2B / Hy-MT3 / 路径（缺省读配置文件）')
    ap.add_argument('--asr', help='识别模型仓库名或本地目录')
    ap.add_argument('--to', help='目标语言（如 Chinese/English）')
    ap.add_argument('--picker', action='store_true', help='采集走系统共享选择器（保底）')
    ap.add_argument('--mt-engine', choices=['local', 'api'], help='local=本地模型 / api=OpenAI兼容')
    ap.add_argument('--api-base', help='API 地址（默认本机 mlx-serve）')
    ap.add_argument('--api-key', help='API Key')
    ap.add_argument('--api-model', help='模型名（不填自动探测）')
    ap.add_argument('--no-ui', action='store_true', help='纯终端输出')
    ap.add_argument('--log', help='字幕存档文件')
    ap.add_argument('--font-size', type=float, default=22)
    ap.add_argument('--width', type=float, default=980)
    ap.add_argument('--opacity', type=float, default=0.18, help='薄纱透明度（0=全透 1=不透）')
    ap.add_argument('--offset-y', type=float, default=150)
    args = ap.parse_args()

    if args.menubar:
        run_menubar(args)
    elif args.no_ui:
        run_headless(args)
    else:
        run_overlay_mode(args)
