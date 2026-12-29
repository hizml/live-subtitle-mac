"""路径、配置、模型定位"""

import json
import math
import os
from pathlib import Path
import tempfile

from .models import LITE_MT, resolve_model

SR = 16000
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_SUPPORT = os.path.expanduser('~/Library/Application Support/LiveSubtitle')
CONFIG_PATH = os.path.join(APP_SUPPORT, 'config.json')
AUDIO_FIFO = os.path.join(APP_SUPPORT, 'audio.fifo')
AGENT_LABEL = 'local.livesubtitle.sccap'
AGENT_SCRIPT = os.path.join(APP_SUPPORT, 'sccap_agent.sh')
LOG_PATH = os.path.expanduser('~/Library/Logs/live-subtitle.log')


def find_sccap():
    """优先用 App 包内的 sccap（继承 App 签名与身份）；开发态用项目里的"""
    root = Path(HERE)
    if root.parent.name == 'Resources' and root.parents[1].name == 'Contents':
        return str(root.parents[1] / 'Helpers' / 'sccap')
    for c in ('/Applications/LiveSubtitle.app/Contents/Helpers/sccap',
              os.path.join(HERE, 'sccap')):
        if os.path.exists(c):
            return c
    return os.path.join(HERE, 'sccap')


SCCAP = find_sccap()


def _local_settings(cfg):
    if not isinstance(cfg, dict):
        return {}
    # Old builds persisted the default 2B alongside the engine selector.
    # A 2B selection made after migration has no such marker.
    clean = {k: v for k, v in cfg.items()
             if k != 'mt_engine' and not k.startswith('api_')}
    if cfg.get('mt_engine') == 'api' or (
            cfg.get('mt_engine') == 'local' and cfg.get('mt') == '2B' and not cfg.get('asr')):
        clean.pop('mt', None)
    return clean


def load_config():
    try:
        with open(CONFIG_PATH) as f:
            cfg = json.load(f)
            return _local_settings(cfg)
    except Exception:
        return {}


def save_config(cfg):
    try:
        os.makedirs(APP_SUPPORT, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode='w', dir=APP_SUPPORT, delete=False) as f:
            json.dump(_local_settings(cfg), f, ensure_ascii=False, indent=2)
        os.replace(f.name, CONFIG_PATH)
        return True
    except OSError as e:
        print(f'[cfg] 保存失败: {e}', flush=True)
        return False


def resolve_mt(arg):
    result = resolve_model(arg)
    if result is None and arg in ('2B', '9B', LITE_MT):
        raise RuntimeError(f'缺少 {arg} 翻译模型，请从菜单栏下载')
    return result or arg


class Tuning:
    """行为参数（分段机制等魔法数字的唯一真源）。可在 config.json 的
    "tuning" 键下按名覆盖，例：{"tuning": {"tick_sec": 0.5, "force_flush_sec": 10}}"""

    tick_sec = 0.1           # 节拍防忙转下限，真实节奏由识别和翻译耗时决定
    asr_window_sec = 13.0    # 识别窗必须盖满整句生命周期(≥force_flush 12s)：窗口小于句长会滑过句首，
                            # 相邻两拍假设公共前缀归零→落定冻结→文字中途停止生长（识别'跟不上趟'真凶）。
                            # 实测12s窗仅0.39s，养得起。
    min_utt_sec = 0.8        # 缓冲低于此不识别
    force_flush_sec = 12.0   # 连续语流强制断句
    utt_cap_sec = 14.0       # 音频环形缓冲上限
    reset_tail_sec = 0.1     # 断句后保留的尾巴。0.3s 曾让上句尾音节在下一窗被 ASR
                             # 重构重发（'rapidly.'式重复词实测根因）；0.1s 只够护
                             # 词头、不够重构出整个词
    loud_gate_sec = 2.0      # 静音超过此时长暂停识别（省GPU）
    period_pause_sec = 0.56  # 英文临时句号还需要右侧词或这段连续静音
    preview_wait_sec = 0.92  # 长预览只增长一两个词时，短等更多上下文
    silence_flush_sec = 1.2  # 静音断句阈值。原则：标点优先（句号问号立即收），
                             # 静音兜底要宽松于换气(0.5-0.9s)而严于真句尾——1.2s，
                             # 否则句中换气被剁成残句（用户原则：不许生硬截断）
    silence_min_sec = 0.8    # 自适应静音阈值的限幅下界：再快的说话人也不在句中换气处剁句
    silence_max_sec = 2.0    # 限幅上界；停顿样本超过它按它计（更长的间歇对"句尾停顿多长"没有更多信息）
    pending_settle_sec = 0.5 # 残余文本稳定期
    converge_clause_sec = 0.8  # 落定收敛：尾部有逗/顿号（说话人自己标了停顿点）→ 停这么久判定说完
    converge_tail_sec = 1.3    # 落定收敛：无标点拖尾 → 需更多证据
    converge_force_sec = 3.0   # 假设振荡改写时的强收：落定零生长持续这么久 → 说完或无望，都收段
    pause_min_sec = 0.3        # 静音阈值采样：短于此的有声间隙不算一次停顿
    rms_loud = 0.008         # 有声判定的 RMS 阈值
    sent_backlog = 8         # 精修队列积压上限（丢最旧）
    idle_restart_sec = 60.0  # 无数据多久重启采集助手
    slot_fuse_sec = 12.0     # 显示槽保险丝（当前句卡死跳过）
    zh_late_sec = 15.0       # 中文精修迟到的最后忍耐（翻译链路异常兜底；正常拥堵靠显示等翻译）

    @classmethod
    def from_config(cls, cfg):
        t = cls()
        tuning = cfg.get('tuning')
        if not isinstance(tuning, dict):
            return t
        for k, v in tuning.items():
            if (type(vars(cls).get(k)) in (float, int) and type(v) in (float, int)
                    and math.isfinite(v) and v > 0):
                setattr(t, k, v)
        t.asr_window_sec = max(t.asr_window_sec, t.force_flush_sec)
        t.utt_cap_sec = max(t.utt_cap_sec, t.asr_window_sec)
        return t
