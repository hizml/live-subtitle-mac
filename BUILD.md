# 构建 LiveSubtitle

## GitHub Actions 打包

在仓库的 **Actions → Build macOS app → Run workflow** 选择分支并运行。需要仓库写权限。使用自己的 fork 时先在 Actions 页面启用工作流。完成后在本次运行的 **Artifacts** 下载 `LiveSubtitle-版本号-macOS-arm64.zip`，用运行摘要里的 SHA-256 核对文件，解压后得到应用。构建产物保留 14 天。

仅手动触发。Apple Silicon 构建机使用锁定依赖跑离线测试，编译采集助手、打包、检查临时签名、解压并验证启动环境。无需配置密钥或签名证书，不下载模型，不进行 GPU 推理或系统音频采集，不创建 Release。

## 在 Mac 上本地打包

在 Apple Silicon Mac 上安装 Xcode 命令行工具和 uv，然后在仓库根目录运行以下命令。已有项目虚拟环境且依赖齐全时可直接执行第二行。

```bash
uv sync --frozen --managed-python --python 3.12
.venv/bin/python -I scripts/build_app.py --out dist
```

构建器生成 `dist/LiveSubtitle.app` 和 `dist/LiveSubtitle.zip`。再次构建时用 `--out dist/next` 选择新目录，已有包会保留。版本取自 `pyproject.toml`。

应用包含原生启动器、采集助手、CPython 和项目运行依赖。试用者无需安装开发工具、配置 Python 或克隆仓库。模型、开发者配置和 API 密钥均不随应用分发。首次运行时按照应用提示准备模型。试用前退出旧版，避免两个版本争用配置和音频。

**兼容性取决于所用的二进制依赖。** 构建器会读取 arm64 依赖的最低系统版本并写入 `Info.plist`。本轮使用的 MLX 0.32.2 二进制要求 macOS 26.2 或更新版本。

## 验收

构建时自动校验签名、应用内模块与采集助手路径，并在临时空用户目录中测试运行时及子进程退出。下面的诊断都不采集系统声音，也不下载模型。

```bash
app=dist/LiveSubtitle.app/Contents/MacOS/LiveSubtitle
"$app" --smoke-test
"$app" --check-gpu
"$app" --check-models sample.wav
```

最后一条要求已缓存默认识别模型和 2B 翻译模型。输入 16 kHz 单声道 PCM16 WAV，程序只处理前 15 秒并在终端输出原文和译文。正式发布前还需在另一台 Mac 用新账户实际验证首次下载、拒绝后重新授权、连续播放和停止后重启。

检查轻量版时，先准备默认识别模型和 Hy-MT3 轻量模型，再用 `"$app" --check-lite sample.wav` 核对整句输出。

## 对外分发

默认采用本机临时签名，未做 Apple 公证。其他 Mac 的系统安全检查可能阻止打开。公开分发前，核对第三方许可和发布身份，用 `--identity` 显式指定 Developer ID Application 证书重新构建，再单独完成公证和装订、重新压缩并测试最终下载包。证书签名会显示持有者身份并请求网络时间戳。构建器不会自动上传或发布应用。
