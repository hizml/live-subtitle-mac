"""首次使用与错误反馈。仅在 AppKit 主线程中调用。"""

from .models import (ANE_ASR, COREML_ASRS, DEFAULT_ASR, DEFAULT_MT, LITE_ASR,
                     LITE_MT, STANDARD_ASR, UNIFIED_ASR, describe_models)


def _alert(title, detail, buttons):
    from AppKit import NSAlert
    alert = NSAlert.alloc().init()
    alert.setMessageText_(title)
    alert.setInformativeText_(detail)
    for text in buttons:
        alert.addButtonWithTitle_(text)
    alert.buttons()[-1].setKeyEquivalent_('\x1b')
    return alert


def present(alert):
    from AppKit import NSApplication
    NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
    return alert.runModal() - 1000


def _guide_models(args, missing):
    asr = getattr(args, 'asr', None) or DEFAULT_ASR
    mt = getattr(args, 'mt', None) or DEFAULT_MT
    name = {
        STANDARD_ASR: 'Qwen3-ASR 1.7B', LITE_ASR: 'Qwen3-ASR 0.6B',
        ANE_ASR: 'Parakeet 120M', UNIFIED_ASR: 'Parakeet Unified 0.6B',
    }.get(asr, '自定义识别')
    mode = {
        '2B': 'Index 2B', '9B': '本地精修 9B + 2B', LITE_MT: 'Hy-MT3 1.8B'
    }.get(mt, '本地翻译')
    if missing:
        info = '从 Hugging Face 下载' + describe_models(missing) + '。'
    else:
        info = '模型已就绪，识别和翻译均可离线使用。'
    if asr in COREML_ASRS:
        info += '仅识别英语。其他语言请点“稍后”，在菜单栏的“语音识别”里选 Qwen3-ASR。'
    choices = []
    if STANDARD_ASR in missing:
        choices.append('语音识别')
    if mt == '2B' and '2B' in missing:
        choices.append('翻译方式')
    if choices:
        info += '想少下载？点“稍后”，在菜单栏的“' + '”或“'.join(choices) + '”里选轻量模型。'
    return name + ' · ' + mode, info


def make_guide(args, missing, languages):
    from AppKit import NSView, NSTextField, NSPopUpButton, NSMakeRect, NSFont
    detail = ('播放视频或播客时，识别和翻译都在本机完成，字幕悬浮在其他窗口上方。'
              '点屏幕顶部的字幕图标可以随时停止。')
    primary = '下载并开始' if missing else '开始字幕'
    alert = _alert('实时字幕', detail, [primary, '预览字幕', '稍后'])
    from AppKit import NSImage
    icon = NSImage.imageWithSystemSymbolName_accessibilityDescription_('captions.bubble.fill', '实时字幕')
    if icon:
        alert.setIcon_(icon)
    view = NSView.alloc().initWithFrame_(NSMakeRect(0, 0, 358, 250))

    def label(text, y, height=22, bold=False):
        lab = NSTextField.wrappingLabelWithString_(text)
        lab.setFrame_(NSMakeRect(0, y, 358, height))
        lab.setFont_(NSFont.boldSystemFontOfSize_(13) if bold else NSFont.systemFontOfSize_(12))
        view.addSubview_(lab)

    label('翻译成', 220, bold=True)
    picker = NSPopUpButton.alloc().initWithFrame_pullsDown_(NSMakeRect(78, 220, 280, 27), False)
    picker.addItemsWithTitles_([name for name, _ in languages])
    picker.selectItemAtIndex_(next((i for i, v in enumerate(languages) if v[1] == args.to), 0))
    view.addSubview_(picker)
    mode, info = _guide_models(args, missing)
    label('01   ' + mode, 183, bold=True)
    label(info, 92, 90)
    label('02   允许系统音频录制', 72, bold=True)
    label('首次开始时按系统提示授权。只处理电脑播放的声音，不使用麦克风，不保存录屏。预览无需授权或下载。', 10, 60)
    alert.setAccessoryView_(view)
    return alert, picker


def confirm_download(missing):
    detail = ('将从 Hugging Face 获取' + describe_models(missing)
              + '。下载完成后自动开始字幕。')
    if any(spec in COREML_ASRS for spec in missing):
        detail += '该识别模型仅支持英语。其他语言请在“语音识别”里选 Qwen3-ASR。'
    return present(_alert('准备本地模型', detail, ['下载并开始', '取消'])) == 0


def show_error(text):
    if '系统音频' in text or '采集器' in text:
        if present(_alert('未连接系统音频', text, ['打开权限设置', '返回菜单'])) == 0:
            open_permissions()
    else:
        present(_alert('未能开始字幕', text + '\n请从菜单栏重新开始或切换翻译方式。', ['知道了']))


def open_permissions():
    from AppKit import NSWorkspace
    from Foundation import NSURL
    NSWorkspace.sharedWorkspace().openURL_(
        NSURL.URLWithString_('x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture'))
