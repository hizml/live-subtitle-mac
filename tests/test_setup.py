import os
import threading
import time

import pytest

from livesub import pipeline as P, setup_ui
from test_pipeline import make_pipe


def test_fresh_install_prefers_small_local_model(monkeypatch):
    from types import SimpleNamespace
    import queue
    monkeypatch.setattr(P, 'load_config', lambda: {})
    p = P.Pipeline(SimpleNamespace(), queue.Queue())
    assert (p.args.mt_engine, p.args.mt, p.args.asr, p.args.to) == ('local', '2B', P.DEFAULT_ASR, 'Chinese')


def test_remote_api_address_validation():
    for url in ['https://example.org/v1', 'http://localhost:1234/v1', 'http://127.0.0.1:1234/v1']:
        assert setup_ui.api_url_ok(url)
    for url in ['https:/', 'https://a:b@example.org', 'https://example.org?key=123',
                'http://example.org', 'https://bad host', 'https://[', 'file:///tmp/test']:
        assert not setup_ui.api_url_ok(url)


@pytest.mark.parametrize('payload', [b'1234', b''])
def test_start_requires_real_pcm(monkeypatch, tmp_path, payload):
    path = str(tmp_path / 'audio.fifo')
    os.mkfifo(path)
    monkeypatch.setattr(P, 'AUDIO_FIFO', path)
    p = make_pipe(monkeypatch, idle_restart_sec=0.5)
    stopped = []

    def writer():
        with open(path, 'wb', buffering=0) as f:
            if payload:
                f.write(payload)
                time.sleep(.05)

    monkeypatch.setattr(p, '_ensure_capture_agent',
                        lambda: threading.Thread(target=writer, daemon=True).start())
    monkeypatch.setattr(p, '_remove_capture_agent', lambda: stopped.append(True))
    if payload:
        fd = p._open_capture()
        assert os.read(fd, 4) == payload
        os.close(fd)
    else:
        with pytest.raises(RuntimeError, match='系统音频'):
            p._open_capture()
        assert stopped == [True]


def test_prefers_bundled_capture_helper(monkeypatch, tmp_path):
    from livesub import config
    root = tmp_path / '试用 位置.app' / 'Contents'
    monkeypatch.setattr(config, 'HERE', str(root / 'Resources' / 'app'))
    assert config.find_sccap() == str(root / 'Helpers' / 'sccap')


def test_menu_api_credentials_are_ephemeral(monkeypatch):
    p = make_pipe(monkeypatch)
    monkeypatch.setattr(P, 'save_config', lambda _: pytest.fail('Unexpected config write'))
    p.switch_way('api', '2B')
    assert p.args.mt_engine == 'api'


def test_lite_uses_one_model_even_with_a_cached_index(monkeypatch):
    p = make_pipe(monkeypatch)
    p.args.mt = P.LITE_MT
    monkeypatch.setattr(P, 'resolve_mt', lambda mt: '/test/' + mt)
    monkeypatch.setattr(P, 'resolve_model', lambda mt: '/test/' + mt)
    def fake_init(self, path, target):
        self.path, self.target = path, target
    monkeypatch.setattr(P.HyTranslator, '__init__', fake_init)
    monkeypatch.setattr(P, 'Translator', lambda *a, **k: pytest.fail('loaded a second model'))
    p.mt = p._build_mt()
    assert p._build_fast_mt() is p.mt
    assert p.mt.path == '/test/Hy-MT3'
    assert '中文' in p.mt._instruction()
    p.mt.target = 'Japanese'
    assert 'Japanese' in p.mt._instruction()
