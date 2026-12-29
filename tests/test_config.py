import json
from types import SimpleNamespace

import pytest

from livesub import config, models


@pytest.fixture
def settings(tmp_path, monkeypatch):
    path = tmp_path / 'config.json'
    monkeypatch.setattr(config, 'APP_SUPPORT', str(tmp_path))
    monkeypatch.setattr(config, 'CONFIG_PATH', str(path))
    return path


@pytest.mark.parametrize('engine', ['api', 'local'])
def test_legacy_defaults_and_saved_local_choice(settings, engine, monkeypatch):
    old = dict(mt_engine=engine, mt='2B', api_base='test', api_model='test',
               api_key='discard-me', to='Japanese', view_mode='study')
    settings.write_text(json.dumps(old))
    prefs = config.load_config()
    assert prefs == dict(to='Japanese', view_mode='study')
    monkeypatch.setattr(models, 'resolve_model', lambda _: None)
    assert models.required_models(SimpleNamespace(**prefs)) == [models.UNIFIED_ASR, 'Hy-MT3']
    assert config.save_config(dict(prefs, mt='2B'))
    assert config.load_config() == dict(prefs, mt='2B')
    assert 'discard-me' not in settings.read_text()
    assert settings.stat().st_mode & 0o077 == 0


@pytest.mark.parametrize('prefs', [
    dict(asr=models.STANDARD_ASR, mt='2B', mt_engine='local'),
    dict(mt='9B', mt_engine='local'), dict(mt='2B'), dict(mt='Hy-MT3')])
def test_keep_local_overrides(settings, prefs):
    assert config.save_config(dict(prefs, api_key='discard-me'))
    assert config.load_config() == {k: v for k, v in prefs.items() if k != 'mt_engine'}
    assert 'discard-me' not in settings.read_text()


def test_invalid_settings(settings):
    for data in ('[]', '{'):
        settings.write_text(data)
        assert config.load_config() == {}


def test_full_translation_repo_uses_same_engine(settings, monkeypatch):
    import queue
    from livesub import pipeline
    args = SimpleNamespace(mt='Xylolabs/Hy-MT3-1.8B-MLX-4bit')
    pipe = pipeline.Pipeline(args, queue.Queue())
    assert args.mt == 'Hy-MT3'
    monkeypatch.setattr(pipeline, 'resolve_mt', lambda _: 'local')
    monkeypatch.setattr(pipeline, 'HyTranslator', lambda path, target: (path, target))
    assert pipe._build_mt() == ('local', 'Chinese')
