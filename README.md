# LiveSubtitle · Mac 实时字幕

把 Mac 上播放的视频、直播、会议或播客翻译成悬浮字幕。默认听英语、显示中文。语音识别与翻译都在本机运行，模型下载后可离线使用。

**[下载测试版](https://github.com/hizml/live-subtitle-mac/releases)** · Apple Silicon · macOS 26.2 或更新版本 · 自带运行环境

在发布页的 Assets 中选择文件名以 `macOS-arm64.zip` 结尾的应用包。当前预发布版使用临时签名，未经 Apple 公证，系统可能阻止打开。请保留旧版，升级前从菜单栏退出旧版。也可以[从源码构建](BUILD.md)。

## 需要多大内存

**默认英语字幕建议至少 8 GB 统一内存，边看视频边运行其他应用推荐 16 GB。** 8 GB 是估算的试用起点，尚未在 8 GB 真机上验证。首次下载约 1.7 GB，指模型文件大小。

| 使用方式 | 整机统一内存建议 |
| --- | --- |
| 默认英语 · Unified + Hy-MT3 | 8 GB 起试用，推荐 16 GB |
| 多语种 · Qwen3-ASR 1.7B + Hy-MT3 | 推荐 16 GB |
| Index 2B 翻译 | 推荐 16 GB |
| Index 9B + 2B 精修 | 建议 32 GB 及以上，两款翻译模型会同时加载 |

在 8 GB Mac 上建议先用默认组合。听其他语言时可先选 Qwen3-ASR 0.6B，继续使用 Hy-MT3。内存紧张时请从菜单栏退出应用。“停止字幕”会保留模型。

## 第一次打开

1. 解压，将 LiveSubtitle.app 放到“应用程序”，双击打开。可先点“预览字幕”，无需下载或授权。
2. **听英语**时选好译文语言，点“下载并开始”。首次从 Hugging Face 下载约 **1.7 GB**，已有模型会复用。**听其他语言**时先点“稍后”，从屏幕顶部的字幕图标进入“语音识别”，选择多语种 Qwen3-ASR，再点“开始字幕”。“翻译到”只决定字幕的输出语言。
3. 按系统提示允许录制系统音频。播放视频，等待第一句字幕。若没有声音，点菜单的“系统音频权限…”，检查“隐私与安全性 → 屏幕与系统音频录制”中的应用或 sccap 权限。按系统提示退出并重开应用。
4. 拖动字幕右侧竖条调整位置。双击竖条暂停画面并选择文字，再双击恢复。可从菜单栏重新打开“使用指南与模型…”。

“停止字幕”停止采集，保留模型以便下次启动。“退出”释放模型内存。下载中断后可重新点“开始字幕”。英文专名、数字、多人重叠讲话和长句都可能出现误识别或误译，请核对重要内容。

## 选择显示方式

- **观影**默认只显示当前译文，长句最多两行。下一句还在翻译时保留上一句。
- **学习**同时展示原文与译文。上方保留上一段，下方跟随当前讲话。
- **优先显示译文**保留两段，有译文后隐藏该段原文。

## 选择本地模型

| 语音识别 | 适用内容 | 约需下载 |
| --- | --- | --- |
| [Parakeet Unified 0.6B](https://huggingface.co/FluidInference/parakeet-unified-en-0.6b-coreml)（默认） | 仅英语，流式识别，带标点 | 608 MB |
| [Parakeet Realtime EOU 120M](https://huggingface.co/FluidInference/parakeet-realtime-eou-120m-coreml) | 仅英语，轻量试用 | 224 MB |
| [Qwen3-ASR 0.6B](https://huggingface.co/mlx-community/Qwen3-ASR-0.6B-4bit) | 多语种，优先减少下载量 | 713 MB |
| [Qwen3-ASR 1.7B](https://huggingface.co/mlx-community/Qwen3-ASR-1.7B-8bit) | 多语种 | 2.47 GB |

**翻译方式**默认使用 [Hy-MT3 1.8B 的 MLX 4-bit 版](https://huggingface.co/Xylolabs/Hy-MT3-1.8B-MLX-4bit)，约 1.04 GB。也可选择 [Index-Translate 2B](https://huggingface.co/IndexTeam/Index-Translate-2B)，或在其基础上增加 [9B](https://huggingface.co/IndexTeam/Index-Translate-9B) 做句末精修。精修需要再下载约 19.3 GB，适合统一内存充足的设备。

切换模型会重启正在运行的字幕。切换识别模型时可以继续使用同一翻译模型。旧版仅保存了本地引擎和 2B、未指定识别模型的配置会采用新默认值。若想继续用 2B，请在“翻译方式”中重新选择。

Parakeet 的编码器通过 Core ML 允许 CPU 与 Apple 神经网络引擎运行，具体分配由系统决定。解码、分词和声学特征在 CPU 上运行，MLX 翻译使用 GPU。Unified 首次收集 320 毫秒音频，随后每 160 毫秒处理一次。翻译会结合标点、停顿、从句与词数判断何时提交。临时译文会随语境修正，音频处理间隔不等于字幕延迟。

## 隐私与开发

采集助手通过 ScreenCaptureKit 处理系统音频，不使用麦克风，不保存屏幕画面。应用不向翻译服务发送音频或识别文本。下载模型会连接 Hugging Face。命令行显式使用 `--log` 会在指定文件保存字幕。配置位于 `~/Library/Application Support/LiveSubtitle/config.json`，采集诊断位于 `~/Library/Logs/live-subtitle.log`。

在装有 uv 和 Xcode 命令行工具的 Apple Silicon Mac 上运行以下命令。

```sh
uv sync --locked --managed-python --python 3.12.13 --no-build
swiftc -O -parse-as-library -o sccap sccap.swift
swiftc -O -parse-as-library -o parakeet parakeet.swift
.venv/bin/python subtitle.py --menubar
```

用 `.venv/bin/python subtitle.py --help` 查看参数。命令行优先于保存的设置。可在配置文件中设置 `asr`、`mt`、`to` 和 `tuning`。多语种示例如下。

```json
{
  "asr": "mlx-community/Qwen3-ASR-1.7B-8bit",
  "mt": "Hy-MT3",
  "to": "Chinese"
}
```

```sh
.venv/bin/python -m pytest tests -q
.venv/bin/python scripts/bench_live.py /tmp/live-audio /tmp/live-report.json
```

基准脚本需要 Samantha 系统语音、ffmpeg 和已缓存的模型。加 `--mt 2B` 可对比翻译模型。脚本按原速送入固定语音，统计句末到中文关键词首次进入观影字幕的时间，并列出未命中结果。该测试不覆盖系统采集、首次加载和真实窗口绘制。详见[打包与验收](BUILD.md)。

## 许可

项目源码采用 [MIT 许可](LICENSE)。[第三方依赖](third_party/README.md) 与模型保留各自许可。模型权重单独下载。两款 Parakeet 使用 NVIDIA 模型的 FluidInference Core ML 转换版。默认翻译模型由 Xylolabs 从[腾讯 Hy-MT3](https://huggingface.co/tencent/Hy-MT3-1.8B) 量化转换。各版本来源与条款请查看上表及对应模型页。
