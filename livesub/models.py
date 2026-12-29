"""模型预检只读本地文件。只有用户确认后才调用 download_models。"""

import io
import json
import os
from pathlib import Path
import re

DEFAULT_ASR = 'mlx-community/Qwen3-ASR-1.7B-8bit'
_ALIASES = {tag: f'IndexTeam/Index-Translate-{tag}' for tag in ('2B', '9B')}
LITE_MT = 'Hy-MT3'
_ALIASES[LITE_MT] = 'Xylolabs/Hy-MT3-1.8B-MLX-4bit'
# 首次下载用已适配的版本。用户已有其他完整快照时优先复用，不要求升级。
_BUILTINS = {
    _ALIASES[LITE_MT]: ('轻量翻译 Hy-MT3', 1_044_698_076, '7a54c629de1d3c6a2cf79e28352f8d33c5f85dd5'),
    DEFAULT_ASR: ('语音识别', 2_467_856_503, 'a8379a2e2f9e313c9292cdf1af4055ab56d50d55'),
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


def _weight_ok(path):
    """只读 safetensors 头部校验数据区长度，无需读入几 GB 权重。"""
    size = path.stat().st_size
    if path.suffix != '.safetensors':
        return size > 0
    with path.open('rb') as f:
        length = int.from_bytes(f.read(8), 'little')
        if not 0 < length < min(size - 8, 100_000_000):
            return False
        header = json.loads(f.read(length))
    end = max(v['data_offsets'][1] for k, v in header.items() if k != '__metadata__')
    return end + length + 8 == size


def _complete(folder, repo):
    try:
        if not isinstance(json.loads((folder / 'config.json').read_text()), dict):
            return False
        if repo in _BUILTINS:
            needed = ['tokenizer_config.json']
            if repo == _ALIASES[LITE_MT]:
                needed.append('chat_template.jinja')
            if repo == DEFAULT_ASR:
                needed.extend(['vocab.json', 'merges.txt', 'preprocessor_config.json'])
            else:
                needed.append('tokenizer.json')
            if not all((folder / f).stat().st_size > 0 for f in needed):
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
    try:
        main = (root / 'refs/main').read_text().strip()
    except (OSError, UnicodeError):
        main = ''
    # refs/main 可能指向中断的下载，也可能不存在（按 commit 下载）。
    for path in sorted(snapshots.glob('*'), key=lambda p: p.name != main):
        if _complete(path, repo):
            return str(path.absolute())
    return None


def uses_refinement(mt):
    return mt in ('9B', _ALIASES['9B'])


def required_models(args):
    specs = [getattr(args, 'asr', None) or DEFAULT_ASR]
    if getattr(args, 'mt_engine', 'local') != 'api':
        mt = getattr(args, 'mt', None) or '2B'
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
            snapshot_download(repo_id=repo, revision=revision, cache_dir=str(_cache()),
                              allow_patterns=_DATA_FILES, tqdm_class=_progress_bar(progress, title))
        except Exception as exc:
            # 不将可能携带签名 URL、令牌的网络异常字符串展示或写入日志。
            raise RuntimeError(f'{label} 下载失败，请检查网络及磁盘空间后重试。'
                               f'（{type(exc).__name__}）') from None
        if not resolve_model(spec):
            raise RuntimeError(f'{label} 文件不完整，请重试或检查 Hugging Face 缓存。')
        progress(f'{label} 已就绪')
