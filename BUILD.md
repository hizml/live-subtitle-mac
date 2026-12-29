# 构建 LiveSubtitle

## GitHub Actions 自动打包

推送到 `main` 或推送 `v*` 标签会自动触发 **Build macOS app**。版本标签须与 `pyproject.toml` 一致，例如 `v0.11.0`。也可在 **Actions → Build macOS app → Run workflow** 手动选择分支。使用自己的 fork 时先在 Actions 页面启用工作流。

Apple Silicon 构建机安装锁定依赖，运行离线测试，编译两个助手，打包，检查签名，解压并验证启动环境。无需配置密钥或签名证书。工作流不下载模型，不运行 GPU 推理或系统音频采集，也不自动发布 Release。

登录 GitHub，在成功运行的 **Artifacts** 中下载 `LiveSubtitle-版本号-macOS-arm64.zip`。产物保留 14 天。可用 `shasum -a 256 文件名` 对照运行摘要中的 SHA-256。公开测试版另见 [Releases](https://github.com/hizml/live-subtitle-mac/releases)。

## 本地打包

在 Apple Silicon Mac 安装 Xcode 命令行工具和 uv 后，在仓库根目录运行以下命令。

```bash
uv sync --locked --managed-python --python 3.12.13 --no-build
.venv/bin/python -m pytest -q tests
.venv/bin/python -I scripts/build_app.py --out dist
```

生成 `dist/LiveSubtitle.app` 和 `dist/LiveSubtitle.zip`。重新构建时请指定新目录，例如 `--out dist/next`。构建器按 arm64 二进制依赖确定最低系统版本并写入 Info.plist。当前 MLX 二进制要求 macOS 26.2 及以上。

应用包含原生启动器、系统音频采集助手、Parakeet 识别助手、CPython、运行依赖及[许可声明](third_party/README.md)。模型及用户配置单独存放。独立安装包无需用户另行安装 Python。

## 离线验收

构建时会自动校验签名、包内模块与助手路径，在临时空用户目录中测试运行时及子进程退出。以下命令均不采集系统声音或下载模型。

```bash
app=dist/LiveSubtitle.app/Contents/MacOS/LiveSubtitle
"$app" --smoke-test
"$app" --check-gpu
"$app" --check-models sample.wav
```

模型检查要求已缓存对应模型。输入 16 kHz 单声道 PCM16 WAV，程序处理前 15 秒并输出原文与译文。它只能验证识别与翻译链路，无法单独证明任务并行。

| 参数 | 识别 | 翻译 |
| --- | --- | --- |
| `--check-models` | Unified 0.6B | Hy-MT3 |
| `--check-lite` | Qwen3-ASR 1.7B | Hy-MT3 |
| `--check-standard` | Qwen3-ASR 1.7B | Index 2B |
| `--check-unified` | Unified 0.6B | Index 2B |
| `--check-ane` | Parakeet 120M | Index 2B |

## 对外分发

当前预发布包采用临时签名，未做 Apple 公证。系统可能阻止打开。面向正式分发时需核对第三方许可与发布身份，使用 `--identity` 显式指定 Developer ID Application 证书重新构建，再完成公证、装订、重新压缩和下载验收。证书签名会显示持有者身份并请求网络时间戳。还需在另一台 Mac 的新账户验证首次下载、拒绝后重新授权、连续播放、停止与重启。
