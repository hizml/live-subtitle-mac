"""首次使用与错误反馈。仅在 AppKit 主线程中调用。"""

from urllib.parse import urlsplit

from .models import LITE_MT, describe_models


def api_url_ok(value):
    try:
        url = urlsplit(value)
        _ = url.port
        return bool(url.hostname and not url.username and not url.password
                    and not url.query and not url.fragment and not any(c.isspace() for c in value)
                    and (url.scheme == 'https' or
                         (url.scheme == 'http' and url.hostname in ('localhost', '127.0.0.1', '::1'))))
    except ValueError:
        return False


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


def make_guide(args, missing, languages):
    from AppKit import NSView, NSTextField, NSPopUpButton, NSMakeRect, NSFont
    api = args.mt_engine == 'api'
    detail = ('播放视频、播客或会议时，字幕会悬浮在其他窗口上方。'
              '点屏幕顶部的字幕图标可以随时停止。')
    primary = '下载并开始' if missing else '开始字幕'
    alert = _alert('实时字幕', detail, [primary, '预览字幕', '稍后'])
    from AppKit import NSImage
    icon = NSImage.imageWithSystemSymbolName_accessibilityDescription_('captions.bubble.fill', '实时字幕')
    if icon:
        alert.setIcon_(icon)
    view = NSView.alloc().initWithFrame_(NSMakeRect(0, 0, 358, 222))

    def label(text, y, height=22, bold=False):
        lab = NSTextField.wrappingLabelWithString_(text)
        lab.setFrame_(NSMakeRect(0, y, 358, height))
        lab.setFont_(NSFont.boldSystemFontOfSize_(13) if bold else NSFont.systemFontOfSize_(12))
        view.addSubview_(lab)

    label('翻译成', 192, bold=True)
    picker = NSPopUpButton.alloc().initWithFrame_pullsDown_(NSMakeRect(78, 192, 280, 27), False)
    picker.addItemsWithTitles_([name for name, _ in languages])
    picker.selectItemAtIndex_(next((i for i, v in enumerate(languages) if v[1] == args.to), 0))
    view.addSubview_(picker)
    mode = '本地识别，API 翻译' if api else '在这台 Mac 上翻译'
    if not api and getattr(args, 'mt', None) == LITE_MT:
        mode = '本地轻量 · Hy-MT3 1.8B'
    label('01   ' + mode, 155, bold=True)
    if missing:
        info = '从 Hugging Face 下载' + describe_models(missing) + '。已下载的模型可重复使用。'
    elif api:
        info = '语音识别模型已就绪。将向所选接口发送识别文本，服务商可能收费。'
    else:
        info = '模型已就绪，识别和翻译均可离线使用。'
    if not api and '2B' in missing and getattr(args, 'mt', '2B') == '2B':
        info += ' 想少下载？点“稍后”，在菜单的“翻译方式”中选“本地轻量”。'
    if api and missing:
        info += ' 接口会收到识别文本，可能收费。'
    label(info, 96, 59)
    label('02   允许系统音频录制', 72, bold=True)
    label('首次开始时按系统提示授权。只处理电脑播放的声音，不使用麦克风，不保存录屏。预览无需授权或下载。', 10, 60)
    alert.setAccessoryView_(view)
    return alert, picker


def confirm_download(missing):
    detail = ('将从 Hugging Face 获取' + describe_models(missing)
              + '。下载完成后自动开始字幕。')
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


def request_api(args):
    """凭据只在内存中保留到退出。更换地址时不复用旧密钥。"""
    from AppKit import NSView, NSTextField, NSSecureTextField, NSMakeRect
    alert = _alert('使用翻译接口', '语音在本机识别。开始后，实时文字会连续发往以下地址，'
                   '可能产生费用。这里填写的设置仅本次有效。', ['使用接口', '取消'])
    view = NSView.alloc().initWithFrame_(NSMakeRect(0, 0, 366, 126))
    fields = []
    for i, (label, value, placeholder) in enumerate([
            ('接口地址', args.api_base, 'https://…/v1'),
            ('模型名称', args.api_model, '留空时尝试自动识别'),
            ('API Key', '', '本地服务可留空')]):
        y = 89 - i*40
        lab = NSTextField.labelWithString_(label)
        lab.setFrame_(NSMakeRect(0, y+2, 76, 22))
        view.addSubview_(lab)
        cls = NSSecureTextField if i == 2 else NSTextField
        field = cls.alloc().initWithFrame_(NSMakeRect(79, y, 285, 25))
        field.setStringValue_(value or '')
        field.setPlaceholderString_(placeholder)
        view.addSubview_(field)
        fields.append(field)
    alert.setAccessoryView_(view)
    alert.window().setInitialFirstResponder_(fields[0])
    while present(alert) == 0:
        base, model, key = [f.stringValue().strip() for f in fields]
        if api_url_ok(base):
            return base.rstrip('/'), model, key
        alert.setInformativeText_('请使用 HTTPS 地址。本机服务可用 http://127.0.0.1:端口/v1。')
    return None
