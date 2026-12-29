import os
import threading
import time
from types import SimpleNamespace

import pytest

from livesub import models, pipeline as P, setup_ui
from test_pipeline import make_pipe


def test_fresh_install_uses_unified_and_hy_mt(monkeypatch):
    import queue
    monkeypatch.setattr(P, 'load_config', lambda: {})
    p = P.Pipeline(SimpleNamespace(), queue.Queue())
    assert (p.args.asr, p.args.mt, p.args.to) == (models.UNIFIED_ASR, models.LITE_MT, 'Chinese')
    title, info = setup_ui._guide_models(SimpleNamespace(), [p.args.asr, p.args.mt])
    assert 'Parakeet Unified' in title and 'Hy-MT3' in title
    assert '1.7 GB' in info and '仅识别英语' in info
    assert '“语音识别”' in info and 'Qwen3-ASR' in info


def test_guide_describes_only_relevant_downloads():
    args = SimpleNamespace(asr=models.STANDARD_ASR, mt='2B')
    title, info = setup_ui._guide_models(args, [models.STANDARD_ASR, '2B'])
    assert '1.7B' in title and '7.0 GB' in info
    assert '“语音识别”' in info and '“翻译方式”' in info
    args.asr = models.LITE_ASR
    args.mt = models.LITE_MT
    title, info = setup_ui._guide_models(args, [])
    assert '0.6B' in title and 'Hy-MT3' in title
    assert '离线' in info and '下载' not in info
    title, info = setup_ui._guide_models(args, [models.LITE_ASR])
    assert '713 MB' in info and '仅识别英语' not in info
    assert '稍后' not in info


@pytest.mark.parametrize('asr, model, size', [
    (models.ANE_ASR, 'Parakeet 120M', '224 MB'),
    (models.UNIFIED_ASR, 'Parakeet Unified 0.6B', '608 MB'),
])
def test_coreml_menu_and_setup_explain_english_only_capture(asr, model, size):
    from livesub import app
    args = SimpleNamespace(asr=asr)
    label = dict((spec, title) for title, spec in models.ASR_CHOICES)[asr]
    assert all(word in label for word in ('仅英语', model, size))
    assert '仅识别英语' in app._language_menu_title(args.asr)
    for spec in (models.STANDARD_ASR, models.LITE_ASR):
        assert '自动识别' in app._language_menu_title(spec)
    title, info = setup_ui._guide_models(args, [asr])
    assert 'Parakeet' in title and size in info and '仅识别英语' in info
    title, info = setup_ui._guide_models(args, [])
    assert '离线' in info and '仅识别英语' in info and '下载' not in info
    assert 'Qwen3-ASR' in info


def test_asr_configuration_and_explicit_path_take_precedence(monkeypatch):
    import queue
    monkeypatch.setattr(P, 'load_config', lambda: {'asr': models.LITE_ASR})
    assert P.Pipeline(SimpleNamespace(), queue.Queue()).args.asr == models.LITE_ASR
    args = SimpleNamespace(asr='/custom/asr')
    assert P.Pipeline(args, queue.Queue()).args.asr == '/custom/asr'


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


def test_translation_switch_persists_selected_model_only(monkeypatch):
    p = make_pipe(monkeypatch)
    saved = []
    monkeypatch.setattr(P, 'save_config', saved.append)
    p.switch_way(models.LITE_MT)
    assert p.args.mt == models.LITE_MT
    assert saved == [{'mt': models.LITE_MT}]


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
