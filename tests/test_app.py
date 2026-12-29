"""应用入口和单实例锁（纯逻辑，锁目录重定向到临时目录）"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from livesub import app


def test_stale_lock_with_recycled_pid_does_not_block_startup(monkeypatch, tmp_path):
    """陈旧锁里的 pid 被别的进程复用（pid 1 = launchd，活着但不是我们）：
    旧版只查 pid 存活 → App 误判"已有实例"直接退出"""
    monkeypatch.setattr(app, 'APP_SUPPORT', str(tmp_path))
    (tmp_path / 'app.lock').write_text('1')
    app._single_instance_guard()                     # 不应退出
    assert (tmp_path / 'app.lock').read_text() == str(os.getpid())


@pytest.mark.parametrize('content', ['', 'not-a-pid'])
def test_corrupt_lock_ignored(monkeypatch, tmp_path, content):
    monkeypatch.setattr(app, 'APP_SUPPORT', str(tmp_path))
    (tmp_path / 'app.lock').write_text(content)
    app._single_instance_guard()
    assert (tmp_path / 'app.lock').read_text() == str(os.getpid())


def test_live_subtitle_instance_still_blocks_startup(monkeypatch, tmp_path):
    monkeypatch.setattr(app, 'APP_SUPPORT', str(tmp_path))
    (tmp_path / 'app.lock').write_text(str(os.getpid()))
    monkeypatch.setattr(app, '_is_subtitle_process', lambda pid: True)
    with pytest.raises(SystemExit):
        app._single_instance_guard()


def test_local_model_menu_starts_with_the_defaults():
    from livesub import models
    assert app.ASR_CHOICES[0][1] == models.UNIFIED_ASR
    assert [spec for _, spec in app.MT_CHOICES] == [models.LITE_MT, '2B', '9B']
    assert '默认' in app.MT_CHOICES[0][0]


def test_cli_describes_local_defaults(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['subtitle.py', '--help'])
    with pytest.raises(SystemExit) as result:
        app.main()
    assert result.value.code == 0
    text = capsys.readouterr().out
    assert 'Hy-MT3' in text and 'Parakeet Unified' in text and '仅英语' in text
    assert 'Qwen3-ASR' in text and '--mt-engine' not in text and '--api-' not in text


def test_obsolete_arguments_are_rejected_without_echoing_values(monkeypatch, capsys):
    monkeypatch.setattr(app, 'run_headless', lambda _: pytest.fail('unexpected start'))
    monkeypatch.setattr(sys, 'argv', ['subtitle.py', '--no-ui', '--api-key', 'dummy-sensitive-value'])
    with pytest.raises(SystemExit) as result:
        app.main()
    assert result.value.code == 2
    out, err = capsys.readouterr()
    assert '--help' in err and 'dummy-sensitive-value' not in out + err
