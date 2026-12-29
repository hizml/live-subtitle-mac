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
    assert m.required_models(SimpleNamespace(mt_engine='api', mt='9B')) == [m.DEFAULT_ASR]
    assert m.required_models(SimpleNamespace()) == [m.DEFAULT_ASR, '2B']
    assert m.required_models(SimpleNamespace(mt='9B')) == [m.DEFAULT_ASR, '2B', '9B']
    assert '7.0 GB' in m.describe_models([m.DEFAULT_ASR, '2B'])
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
    assert m.resolve_model(m.DEFAULT_ASR) == str(latest)
    (latest / 'merges.txt').unlink()
    assert m.resolve_model(m.DEFAULT_ASR) == str(old)
    weights = old / 'model.safetensors'
    weights.write_bytes(weights.read_bytes()[:-1])
    assert m.resolve_model(m.DEFAULT_ASR) is None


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
    models = [m.DEFAULT_ASR, '2B']
    with pytest.raises(RuntimeError, match='重试') as exc:
        m.download_models(models, messages.append)
    assert 'secret' not in str(exc.value)
    assert any('1.00 GB' in text for text in messages)
    m.download_models(models, messages.append)
    m.download_models(models, messages.append)
    assert calls == [m.DEFAULT_ASR, 'IndexTeam/Index-Translate-2B', 'IndexTeam/Index-Translate-2B']
    assert m.required_models(SimpleNamespace()) == []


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
    assert '3.5 GB' in m.describe_models(need)
    path = _model(hub / 'models--Xylolabs--Hy-MT3-1.8B-MLX-4bit/snapshots/abc')
    assert not m.resolve_model(m.LITE_MT)
    (path / 'chat_template.jinja').write_text('{{ messages }}')
    assert m.required_models(lite) == [m.DEFAULT_ASR]
    assert m.resolve_model(m.LITE_MT) == str(path)


def test_lite_cannot_silently_download_as_a_different_model(hub):
    from livesub.config import resolve_mt
    with pytest.raises(RuntimeError, match='Hy-MT3'):
        resolve_mt(m.LITE_MT)
