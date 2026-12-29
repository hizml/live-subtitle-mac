"""模型预检只读本地文件。只有用户确认后才调用 download_models。"""

import io
import json
import os
from pathlib import Path
import re
import stat

STANDARD_ASR = 'mlx-community/Qwen3-ASR-1.7B-8bit'
LITE_ASR = 'mlx-community/Qwen3-ASR-0.6B-4bit'
ANE_ASR = 'FluidInference/parakeet-realtime-eou-120m-coreml'
UNIFIED_ASR = 'FluidInference/parakeet-unified-en-0.6b-coreml'
DEFAULT_ASR = UNIFIED_ASR
ASR_CHOICES = (
    ('默认 · 仅英语 · Parakeet Unified 0.6B（608 MB）', UNIFIED_ASR),
    ('多语种 · Qwen3-ASR 1.7B（2.47 GB）', STANDARD_ASR),
    ('多语种轻量 · Qwen3-ASR 0.6B（713 MB）', LITE_ASR),
    ('仅英语 · Parakeet 120M（Core ML · 224 MB，试用）', ANE_ASR),
)
_ALIASES = {tag: f'IndexTeam/Index-Translate-{tag}' for tag in ('2B', '9B')}
LITE_MT = 'Hy-MT3'
DEFAULT_MT = LITE_MT
_ALIASES[LITE_MT] = 'Xylolabs/Hy-MT3-1.8B-MLX-4bit'
# 仅下载 160ms 推理所需的编译产物。前处理在本机完成，排除预处理模型及转换脚本。
_ANE_FILES = {
    '160ms/vocab.json': 17_437,
    '160ms/streaming_encoder.mlmodelc/analytics/coremldata.bin': 243,
    '160ms/streaming_encoder.mlmodelc/coremldata.bin': 670,
    '160ms/streaming_encoder.mlmodelc/metadata.json': 5_327,
    '160ms/streaming_encoder.mlmodelc/model.mil': 639_646,
    '160ms/streaming_encoder.mlmodelc/weights/weight.bin': 212_691_776,
    '160ms/decoder.mlmodelc/analytics/coremldata.bin': 243,
    '160ms/decoder.mlmodelc/coremldata.bin': 497,
    '160ms/decoder.mlmodelc/metadata.json': 3_283,
    '160ms/decoder.mlmodelc/model.mil': 7_409,
    '160ms/decoder.mlmodelc/weights/weight.bin': 7_873_600,
    '160ms/joint_decision.mlmodelc/analytics/coremldata.bin': 243,
    '160ms/joint_decision.mlmodelc/coremldata.bin': 493,
    '160ms/joint_decision.mlmodelc/metadata.json': 3_181,
    '160ms/joint_decision.mlmodelc/model.mil': 9_608,
    '160ms/joint_decision.mlmodelc/weights/weight.bin': 2_794_182,
}
# Unified 的 320ms int8 流式编码器使用根目录词表和单步联合决策模型。
_UNIFIED_FILES = {
    'parakeet_unified_decoder.mlmodelc/analytics/coremldata.bin': 243,
    'parakeet_unified_decoder.mlmodelc/coremldata.bin': 560,
    'parakeet_unified_decoder.mlmodelc/model.mil': 13_102,
    'parakeet_unified_decoder.mlmodelc/weights/weight.bin': 14_429_952,
    'parakeet_unified_encoder_streaming_70_2_2_int8.mlmodelc/analytics/coremldata.bin': 243,
    'parakeet_unified_encoder_streaming_70_2_2_int8.mlmodelc/coremldata.bin': 513,
    'parakeet_unified_encoder_streaming_70_2_2_int8.mlmodelc/model.mil': 924_694,
    'parakeet_unified_encoder_streaming_70_2_2_int8.mlmodelc/weights/weight.bin': 589_486_784,
    'parakeet_unified_joint_decision_single_step.mlmodelc/analytics/coremldata.bin': 243,
    'parakeet_unified_joint_decision_single_step.mlmodelc/coremldata.bin': 556,
    'parakeet_unified_joint_decision_single_step.mlmodelc/model.mil': 9_611,
    'parakeet_unified_joint_decision_single_step.mlmodelc/weights/weight.bin': 3_446_978,
    'vocab.json': 15_088,
}
_COREML_FILES = {ANE_ASR: _ANE_FILES, UNIFIED_ASR: _UNIFIED_FILES}
COREML_ASRS = tuple(_COREML_FILES)
# MLX 模型可复用已有完整快照。Core ML 的文件清单和形状与具体版本绑定。
_BUILTINS = {
    _ALIASES[LITE_MT]: ('轻量翻译 Hy-MT3', 1_044_698_076, '7a54c629de1d3c6a2cf79e28352f8d33c5f85dd5'),
    STANDARD_ASR: ('语音识别 1.7B', 2_467_856_503, 'a8379a2e2f9e313c9292cdf1af4055ab56d50d55'),
    LITE_ASR: ('轻量识别 0.6B', 712_778_752, '313d850181767edf09f00a9c289becca70e58cd0'),
    ANE_ASR: ('英语识别 Parakeet 120M', sum(_ANE_FILES.values()), '40a23f4c0b333aa17ad8c0f2ea47ec2347f2f355'),
    UNIFIED_ASR: ('英语识别 Parakeet Unified 0.6B', sum(_UNIFIED_FILES.values()),
                  'd32e972dd4315f1dc3f6be28fb2aab0ab3e80358'),
    _ALIASES['2B']: ('实时翻译 2B', 4_571_120_486, '1d86d63a17a5fdc1e4e9060297e1e912b4b41bee'),
    _ALIASES['9B']: ('整句精修 9B', 19_329_278_206, 'bd6d8a91199a2a72c009fbd01d575066249d89ba'),
}
_DATA_FILES = ['*.json', '*.safetensors', '*.txt', '*.jinja', '*.model',
               '*.tiktoken', '*.npz', '*.jsonl', '*.yaml']


def _cache():
    # 保持和 huggingface_hub 的路径约定一致，打开菜单时无需加载下载库。
    default = Path(os.getenv('XDG_CACHE_HOME', '~/.cache')) / 'huggingface'
    home = Path(os.getenv('HF_HOME', default))
    path = os.getenv('HF_HUB_CACHE') or os.getenv('HUGGINGFACE_HUB_CACHE') or home / 'hub'
    return Path(os.path.expandvars(path)).expanduser()


def _repo(spec):
    if spec in _ALIASES:
        return _ALIASES[spec]
    if (spec.startswith(('.', '~', '/')) or Path(spec).exists()
            or not re.fullmatch(r'[\w.-]+(?:/[\w.-]+)?', spec)
            or '..' in spec or '--' in spec):
        return None
    return spec


def _asset_ok(path, expected_size=None):
    """不把未拉取的 Git LFS 指针当成已安装的数据文件。"""
    details = path.stat()
    if not stat.S_ISREG(details.st_mode) or not details.st_size:
        return False
    if expected_size is not None and details.st_size != expected_size:
        return False
    if details.st_size > 1024:
        return True
    with path.open('rb') as f:
        return not f.readline(100).startswith(b'version https://git-lfs.github.com/spec/')


def _weight_ok(path):
    """只读 safetensors 头部校验数据区长度，无需读入几 GB 权重。"""
    if path.suffix != '.safetensors':
        return _asset_ok(path)
    size = path.stat().st_size
    with path.open('rb') as f:
        length = int.from_bytes(f.read(8), 'little')
        if not 0 < length < min(size - 8, 100_000_000):
            return False
        header = json.loads(f.read(length))
    end = max(v['data_offsets'][1] for k, v in header.items() if k != '__metadata__')
    return end + length + 8 == size


def _complete(folder, repo):
    try:
        if repo in _COREML_FILES:
            return all(_asset_ok(folder / name, size) for name, size in _COREML_FILES[repo].items())
        if not isinstance(json.loads((folder / 'config.json').read_text()), dict):
            return False
        if repo in _BUILTINS:
            needed = ['tokenizer_config.json']
            if repo == _ALIASES[LITE_MT]:
                needed.append('chat_template.jinja')
            if repo in (STANDARD_ASR, LITE_ASR):
                needed.extend(['vocab.json', 'merges.txt', 'preprocessor_config.json'])
            else:
                needed.append('tokenizer.json')
            if not all(_asset_ok(folder / f) for f in needed):
                return False
        index = folder / 'model.safetensors.index.json'
        if index.is_file():
            shards = set(json.loads(index.read_text())['weight_map'].values())
            return bool(shards) and all(Path(s).name == s and _weight_ok(folder / s)
                                        for s in shards)
        # 分片模型的索引可能尚未下完，不把单个分片当作完整模型。
        files = list(folder.glob('*.safetensors')) or list(folder.glob('*.npz'))
        return bool(files) and all('-of-' not in p.name and _weight_ok(p) for p in files)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError):
        return False


def resolve_model(spec):
    """返回本地模型目录，未安装或不完整时返回 None。"""
    if not spec:
        return None
    spec = os.fspath(spec)
    repo = _repo(spec)
    if repo is None:
        path = Path(spec).expanduser()
        return str(path.absolute()) if _complete(path, None) else None
    root = _cache() / ('models--' + repo.replace('/', '--'))
    snapshots = root / 'snapshots'
    if repo in _COREML_FILES:
        path = snapshots / _BUILTINS[repo][2]
        return str(path.absolute()) if _complete(path, repo) else None
    try:
        main = (root / 'refs/main').read_text().strip()
    except (OSError, UnicodeError):
        main = ''
    # refs/main 可能指向中断的下载，也可能不存在（按 commit 下载）。
    for path in sorted(snapshots.glob('*'), key=lambda p: p.name != main):
        if _complete(path, repo):
            return str(path.absolute())
    return None


def canonical_mt(mt):
    return next((key for key, repo in _ALIASES.items() if mt == repo), mt)


def uses_refinement(mt):
    return mt in ('9B', _ALIASES['9B'])


def required_models(args):
    specs = [getattr(args, 'asr', None) or DEFAULT_ASR]
    mt = getattr(args, 'mt', None) or DEFAULT_MT
    if uses_refinement(mt):
        specs.append('2B')
    specs.append(mt)
    return [s for s in dict.fromkeys(specs) if not resolve_model(s)]


def describe_models(specs):
    labels, size, unknown = [], 0, False
    for spec in specs:
        label, n, _ = _BUILTINS.get(spec, _BUILTINS.get(_ALIASES.get(spec), (str(spec), 0, None)))
        labels.append(label)
        size += n
        unknown |= not n
    if not labels:
        return '本地模型已就绪'
    amount = f'约 {size / 1e9:.1f} GB' if size else ''
    if 0 < size < 1e9:
        amount = f'约 {size / 1e6:.0f} MB'
    if unknown:
        amount += ('，另有' if size else '') + '自定义模型大小未知'
    return '、'.join(labels) + f'（{amount}）'


def _progress_bar(progress, title):
    from tqdm.auto import tqdm

    class ModelProgress(tqdm):
        def __init__(self, *args, **kwargs):
            kwargs.update(file=io.StringIO(), mininterval=0.3, leave=False)
            super().__init__(*args, **kwargs)

        def display(self, *args, **kwargs):
            # Hub 动态增加分母，直接用百分比会在分片开始时出现倒退。
            if self.unit == 'B' and self.desc.startswith('Downloading') and self.n:
                progress(f'{title} · 已下载 {self.n / 1e9:.2f} GB')

    return ModelProgress


def download_models(specs, progress):
    """在工作线程中调用。复用 Hub 缓存，重试时跳过已完成的模型。"""
    missing = [s for s in dict.fromkeys(specs) if not resolve_model(s)]
    for i, spec in enumerate(missing, 1):
        repo = _repo(os.fspath(spec))
        if not repo:
            raise RuntimeError(f'请检查本地模型目录及文件是否完整：{spec}')
        label, _, revision = _BUILTINS.get(repo, (repo, 0, None))
        title = f'正在下载 {label}（{i}/{len(missing)}）'
        progress(title)
        try:
            from huggingface_hub import snapshot_download
            patterns = list(_COREML_FILES.get(repo, _DATA_FILES))
            snapshot_download(repo_id=repo, revision=revision, cache_dir=str(_cache()),
                              allow_patterns=patterns, tqdm_class=_progress_bar(progress, title))
        except Exception as exc:
            # 不将可能携带签名 URL、令牌的网络异常字符串展示或写入日志。
            raise RuntimeError(f'{label} 下载失败，请检查网络及磁盘空间后重试。'
                               f'（{type(exc).__name__}）') from None
        if not resolve_model(spec):
            raise RuntimeError(f'{label} 文件不完整，请重试或检查 Hugging Face 缓存。')
        progress(f'{label} 已就绪')
