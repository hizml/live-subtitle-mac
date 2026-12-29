"""本地模型预检、断点重试与显式下载。所有模型都用临时目录中的小文件。"""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from livesub import models as m


@pytest.fixture
def hub(tmp_path, monkeypatch):
    monkeypatch.setenv('HF_HUB_CACHE', str(tmp_path))
    return tmp_path


def _weights(path):
    header = b'{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    path.write_bytes(len(header).to_bytes(8, 'little') + header + bytes(4))


def _model(path):
    path.mkdir(parents=True)
    for name in ['config.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt',
                 'preprocessor_config.json', 'tokenizer.json']:
        (path / name).write_text('{}')
    _weights(path / 'model.safetensors')
    return path


def test_modes_and_disk_estimates(hub):
    assert (m.DEFAULT_ASR, m.DEFAULT_MT) == (m.UNIFIED_ASR, m.LITE_MT)
    assert '1.7 GB' in m.describe_models(m.required_models(SimpleNamespace()))
    assert m.required_models(SimpleNamespace()) == [m.UNIFIED_ASR, m.LITE_MT]
    assert m.required_models(SimpleNamespace(mt='9B')) == [m.DEFAULT_ASR, '2B', '9B']
    assert '7.0 GB' in m.describe_models([m.STANDARD_ASR, '2B'])
    assert '19.3 GB' in m.describe_models(['9B'])
    assert '未知' in m.describe_models(['someone/custom'])
    _model(hub / 'models--IndexTeam--Index-Translate-2B/snapshots/stable')
    assert m.required_models(SimpleNamespace(mt='9B')) == [m.DEFAULT_ASR, '9B']


def test_reference_and_partial_download(hub):
    repo = hub / 'models--mlx-community--Qwen3-ASR-1.7B-8bit'
    old = _model(repo / 'snapshots/aaa')
    latest = _model(repo / 'snapshots/bbb')
    (repo / 'refs').mkdir()
    (repo / 'refs/main').write_text('bbb\n')
    assert m.resolve_model(m.STANDARD_ASR) == str(latest)
    (latest / 'merges.txt').unlink()
    assert m.resolve_model(m.STANDARD_ASR) == str(old)
    weights = old / 'model.safetensors'
    weights.write_bytes(weights.read_bytes()[:-1])
    assert m.resolve_model(m.STANDARD_ASR) is None


def test_broken_shard_and_custom_path(hub):
    path = _model(hub / 'models--org--name/snapshots/v1')
    (path / 'model.safetensors').rename(path / 'model-00001-of-00002.safetensors')
    assert m.resolve_model('org/name') is None
    shards = {str(n): f'model-{n:05d}-of-00002.safetensors' for n in (1, 2)}
    (path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': shards}))
    assert m.resolve_model(path) is None
    _weights(path / shards['2'])
    assert m.resolve_model('org/name') == m.resolve_model(str(path)) == str(path)
    (path / 'config.json').write_text('{')
    assert m.resolve_model(path) is None


def test_explicit_download_retries_only_missing(hub, monkeypatch):
    calls, messages = [], []

    def download(repo_id, revision, cache_dir, allow_patterns, tqdm_class):
        calls.append(repo_id)
        assert '*.safetensors' in allow_patterns and '*.py' not in allow_patterns
        assert cache_dir == str(hub) and revision
        if len(calls) == 2:
            raise OSError('https://example.org?signature=secret')
        with tqdm_class(total=2e9, desc='Downloading bytes', unit='B') as bar:
            bar.update(1e9)
            bar.refresh()
        return _model(hub / ('models--' + repo_id.replace('/', '--')) / 'snapshots' / revision)

    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(snapshot_download=download))
    models = [m.STANDARD_ASR, '2B']
    with pytest.raises(RuntimeError, match='重试') as exc:
        m.download_models(models, messages.append)
    assert 'secret' not in str(exc.value)
    assert any('1.00 GB' in text for text in messages)
    m.download_models(models, messages.append)
    m.download_models(models, messages.append)
    assert calls == [m.STANDARD_ASR, 'IndexTeam/Index-Translate-2B', 'IndexTeam/Index-Translate-2B']
    assert m.required_models(SimpleNamespace(asr=m.STANDARD_ASR, mt='2B')) == []


def test_local_path_never_downloaded_and_bad_snapshot_rejected(hub, monkeypatch):
    calls = []
    fake = SimpleNamespace(snapshot_download=lambda **kw: calls.append(kw['repo_id']))
    monkeypatch.setitem(sys.modules, 'huggingface_hub', fake)
    with pytest.raises(RuntimeError, match='本地模型目录'):
        m.download_models([str(hub / 'missing')], lambda msg: None)
    assert calls == []
    with pytest.raises(RuntimeError, match='文件不完整'):
        m.download_models(['org/name'], lambda msg: None)
    assert calls == ['org/name']


def test_lite_requires_only_its_own_translator_and_template(hub):
    lite = SimpleNamespace(mt=m.LITE_MT)
    need = m.required_models(lite)
    assert need == [m.DEFAULT_ASR, m.LITE_MT]
    assert '1.7 GB' in m.describe_models(need)
    path = _model(hub / 'models--Xylolabs--Hy-MT3-1.8B-MLX-4bit/snapshots/abc')
    assert not m.resolve_model(m.LITE_MT)
    (path / 'chat_template.jinja').write_text('{{ messages }}')
    assert m.required_models(lite) == [m.DEFAULT_ASR]
    assert m.resolve_model(m.LITE_MT) == str(path)


def test_lite_cannot_silently_download_as_a_different_model(hub):
    from livesub.config import resolve_mt
    with pytest.raises(RuntimeError, match='Hy-MT3'):
        resolve_mt(m.LITE_MT)


def test_lite_asr_download_pins_revision_and_reuses_complete_cache(hub, monkeypatch):
    assert [spec for _, spec in m.ASR_CHOICES] == [m.UNIFIED_ASR, m.STANDARD_ASR, m.LITE_ASR, m.ANE_ASR]
    lite = SimpleNamespace(asr=m.LITE_ASR, mt=m.LITE_MT)
    assert m.required_models(lite) == [m.LITE_ASR, m.LITE_MT]
    assert '1.8 GB' in m.describe_models(m.required_models(lite))
    assert '713 MB' in m.describe_models([m.LITE_ASR])
    calls = []

    def fetch(repo_id, revision, **kwargs):
        calls.append((repo_id, revision))
        path = _model(hub / ('models--' + repo_id.replace('/', '--')) / 'snapshots' / revision)
        # 两个 Qwen ASR 版本都使用词表 + merges，没有 tokenizer.json。
        (path / 'tokenizer.json').unlink()
        return path

    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(snapshot_download=fetch))
    m.download_models([m.LITE_ASR], lambda _: None)
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    m.download_models([m.LITE_ASR], lambda _: None)
    assert calls == [('mlx-community/Qwen3-ASR-0.6B-4bit', '313d850181767edf09f00a9c289becca70e58cd0')]
    assert m.required_models(lite) == [m.LITE_MT]


@pytest.mark.parametrize('name', ['merges.txt', 'vocab.json', 'preprocessor_config.json',
                                  'tokenizer_config.json', 'model.safetensors'])
def test_lite_asr_skips_git_lfs_pointer_or_missing_file(hub, name):
    repo = hub / ('models--' + m.LITE_ASR.replace('/', '--'))
    selected = _model(repo / 'snapshots/main')
    (repo / 'refs').mkdir()
    (repo / 'refs/main').write_text('main')
    (selected / name).write_text('version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 71814\n')
    assert m.resolve_model(m.LITE_ASR) is None
    (selected / name).unlink()
    assert m.resolve_model(m.LITE_ASR) is None
    fallback = _model(repo / 'snapshots/old')
    assert m.resolve_model(m.LITE_ASR) == str(fallback)


def _coreml_cache(path, asr):
    # 稀疏占位文件，模拟包含子目录的 Core ML 编译产物。
    for name, size in m._COREML_FILES[asr].items():
        f = path / name
        f.parent.mkdir(parents=True, exist_ok=True)
        with f.open('wb') as stream:
            stream.truncate(size)
    return path


@pytest.mark.parametrize('asr, revision, size', [
    (m.ANE_ASR, '40a23f4c0b333aa17ad8c0f2ea47ec2347f2f355', 224_047_838),
    (m.UNIFIED_ASR, 'd32e972dd4315f1dc3f6be28fb2aab0ab3e80358', 608_328_567),
])
def test_coreml_download_is_pinned_minimal_and_reusable(hub, monkeypatch, asr, revision, size):
    repo = hub / ('models--' + asr.replace('/', '--'))
    children = ['coremldata.bin', 'analytics/coremldata.bin', 'model.mil', 'weights/weight.bin']
    if asr == m.ANE_ASR:
        prefix, models = '160ms/', ('streaming_encoder', 'decoder', 'joint_decision')
        children.append('metadata.json')
    else:
        prefix, models = '', ('parakeet_unified_encoder_streaming_70_2_2_int8',
                              'parakeet_unified_decoder', 'parakeet_unified_joint_decision_single_step')
    expected = {prefix + 'vocab.json'}
    expected.update(f'{prefix}{name}.mlmodelc/{child}' for child in children for name in models)
    assert set(m._COREML_FILES[asr]) == expected
    assert sum(m._COREML_FILES[asr].values()) == size
    assert f'{size / 1e6:.0f} MB' in m.describe_models([asr])
    assert m.required_models(SimpleNamespace(asr=asr)) == [asr, m.DEFAULT_MT]

    # refs/main 即使完整也不能替代已验证版本。
    (repo / 'refs').mkdir(parents=True)
    (repo / 'refs/main').write_text('other')
    _coreml_cache(repo / 'snapshots/other', asr)
    assert m.resolve_model(asr) is None
    calls = []

    def fetch(**kwargs):
        calls.append(kwargs['repo_id'])
        assert kwargs['revision'] == revision and kwargs['cache_dir'] == str(hub)
        assert set(kwargs['allow_patterns']) == expected
        return _coreml_cache(repo / 'snapshots' / revision, asr)

    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(snapshot_download=fetch))
    m.download_models([asr], lambda _: None)
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    m.download_models([asr], lambda _: None)
    assert calls == [asr]
    assert m.resolve_model(asr) == str(repo / 'snapshots' / revision)
    assert m.required_models(SimpleNamespace(asr=asr, mt=m.LITE_MT)) == [m.LITE_MT]


@pytest.mark.parametrize('asr', [m.ANE_ASR, m.UNIFIED_ASR])
def test_coreml_rejects_missing_or_truncated_nested_files(hub, asr):
    repo = hub / ('models--' + asr.replace('/', '--'))
    root = _coreml_cache(repo / 'snapshots' / m._BUILTINS[asr][2], asr)
    for name, size in m._COREML_FILES[asr].items():
        file = root / name
        file.unlink()
        assert m.resolve_model(asr) is None, name
        with file.open('wb') as stream:
            stream.truncate(size - 1)
            assert m.resolve_model(asr) is None, name
            stream.truncate(size)
    assert m.resolve_model(asr) == str(root)
