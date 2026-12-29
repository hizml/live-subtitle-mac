# LiveSubtitle · 实时字幕

把 Mac 正在播放的视频、会议或播客转成悬浮双语字幕。默认在本机识别语音并翻译成中文，翻译语言可以在菜单栏切换。

## 获取应用

在 GitHub 上可从已成功的 **Actions → Build macOS app** 运行页下载试用 ZIP，也可在自己的 fork 手动打包。没有可用产物时，参见[构建步骤](BUILD.md)。下载构建产物需要登录 GitHub。

## 第一次打开

想少下载时，首次打开选“稍后”，在菜单栏选择“翻译方式 → 本地轻量 · Hy-MT3 1.8B（试用）”，然后点“开始字幕”。没有缓存时，轻量档合计约 3.5 GB。

本次独立试用包适用于 **Apple Silicon，macOS 26.2 或更新版本**。版本下限取决于打包时所用的 MLX 二进制。应用含运行环境，不用另装 Python。试用包为临时签名，尚未完成 Apple 公证，其他 Mac 可能阻止打开。

1. 解压后把 LiveSubtitle.app 放在固定位置。已有旧版时请先从菜单栏退出旧版，保留原应用。
2. 双击应用。选“预览字幕”即可看位置和字号，无需联网或采集。点屏幕顶部的字幕气泡打开菜单，在“使用指南与模型…”里可再次查看引导。
3. 选择目标语言，点“下载并开始”。本地实时档首次从 Hugging Face 获取识别模型和翻译模型，共约 **7.0 GB**。已缓存的文件会复用。已备齐模型时直接点“开始字幕”。
4. 按系统提示允许采集。没收到声音时，用菜单里的“系统音频权限…”进入“隐私与安全性 → 屏幕与系统音频录制”，检查实时字幕或 sccap 的权限。更改后按系统提示退出并重开，再点“开始字幕”。
5. 播放有人说话的内容。上方保留上一句，下方显示正在说的内容。口语识别和临时译文会随上下文修正。可拖动右侧竖条移动，双击竖条暂停画面并选择文字，再次双击恢复。菜单里可勾选“优先显示译文”。

“停止字幕”停止音频采集，模型留在内存中以便下次快速启动。选“退出”释放内存。

## 翻译方式

| 选项 | 使用场景 | 需要准备 |
| --- | --- | --- |
| 本地实时 · 2B | 看视频、直播，默认推荐 | Qwen3-ASR 1.7B 8bit + Index-Translate 2B，合计约 7.0 GB 下载量 |
| 本地轻量 · Hy-MT3 1.8B | 试用轻量跟译，临时译文和整句使用同一模型 | 同一语音模型 + [Hy-MT3 1.8B 社区 MLX 4-bit](https://huggingface.co/Xylolabs/Hy-MT3-1.8B-MLX-4bit)，合计约 3.5 GB |
| 本地精修 · 9B + 2B | 想在句末用大模型重译 | 另下约 19.3 GB，整套运行预计占用约 23 GB 统一内存，处理可能更慢 |
| 配置 API 翻译 | 已有兼容接口 | 仍在本机运行识别模型，约 2.5 GB 下载量。向所选接口持续发送识别文本，可能计费 |

采集助手使用 ScreenCaptureKit 获取系统音频，不使用麦克风，不保存屏幕画面。默认本地模式在模型就绪后可离线工作。API 模式支持带 /v1 的 HTTPS 地址或本机 HTTP 服务。菜单中输入的 API 密钥仅在本次运行中使用。切换翻译方式前请留意原始语音的隐私。

下载中断时可再次点击“开始字幕”。若连接不到 Hugging Face，可在其他可联网的环境准备完整模型快照，再通过下方的本地目录配置指定。出现 ⚠ 时当前译文不可用，字幕会保留原文，请检查菜单首行提示。

## 从源码运行

在安装了 uv 和 Xcode 命令行工具的 Apple Silicon Mac 上：

```sh
uv sync --frozen --managed-python --python 3.12
swiftc -O -parse-as-library -o sccap sccap.swift
.venv/bin/python subtitle.py --menubar
```

```sh
.venv/bin/python subtitle.py --mt 2B --to Japanese
.venv/bin/python subtitle.py --no-ui --log captions.txt
.venv/bin/python subtitle.py --help
```

首次准备模型建议用菜单栏模式。配置文件位于 `~/Library/Application Support/LiveSubtitle/config.json`。保留已有配置，命令行参数优先。可指定兼容 mlx-audio 的识别模型、兼容 mlx-lm 的翻译模型、目标语言或本地目录。自选模型需自行验证兼容性。自定义示例：

```json
{
  "mt_engine": "local",
  "asr": "mlx-community/Qwen3-ASR-1.7B-8bit",
  "mt": "2B",
  "to": "Chinese",
  "translation_only": false
}
```

行为参数可通过配置文件的 `tuning` 对象覆盖。详细含义见 `livesub/config.py`。独立应用优先使用包内采集器。开发环境若已安装旧版，仍可复用其已授权的采集器。采集器诊断位于 `~/Library/Logs/live-subtitle.log`，命令行的 `--log` 会另存原文和译文。

## 验证与构建

```sh
.venv/bin/python -m pytest tests -q
.venv/bin/python scripts/bench_live.py /tmp/live-audio /tmp/live-report.json
```

基准脚本需要 macOS 自带 Samantha 语音、ffmpeg 和对应的本地模型。命令末尾加 `--mt Hy-MT3` 可测轻量档，请为两次运行分别指定报告文件。以原速将固定语音输入识别缓冲，记录每句话音频结束到中文关键词首次进入两段显示文本的时间。按 150 毫秒轮询，报告同时列出未命中和原始事件。该测试不覆盖系统采集、首次加载、窗口像素绘制或所有译文的质量。

已有整句作为 Qwen3-ASR 解码前缀，当前句仍允许修正。最后一拍音频与已确认句界相符且检测到停顿时，释放已识别的开头。连续无停顿、噪声或多人重叠仍可能影响准确度。识别与翻译串行访问 GPU，未开始的临时翻译合并为最新一次。会话编号隔离旧请求。

详见 [构建与验收](BUILD.md)。发布前需另行核对第三方许可、签名、公证与新设备权限。

## 许可与模型

本仓库的项目源码使用 [MIT 许可](LICENSE)。模型权重不在仓库中，使用时请分别查看 [Qwen3-ASR](https://huggingface.co/mlx-community/Qwen3-ASR-1.7B-8bit)、[Index-Translate-2B](https://huggingface.co/IndexTeam/Index-Translate-2B)、[Index-Translate-9B](https://huggingface.co/IndexTeam/Index-Translate-9B)、[Hy-MT3](https://huggingface.co/tencent/Hy-MT3-1.8B) 和上表所列社区量化版的说明。第三方库保留各自的许可。
