"""Private entry point for the embedded interpreter, including offline diagnostics."""
import os
import re
import sys
from pathlib import Path

APP = Path(__file__).resolve().parent
CONTENTS = APP.parents[1]
STDLIB = Path(sys.prefix) / 'lib' / f'python{sys.version_info.major}.{sys.version_info.minor}'
sys.path += [str(STDLIB / 'site-packages'), str(APP)]


def smoke_test(gpu):
    os.environ['HF_HUB_OFFLINE'] = '1'
    import AppKit, Quartz, certifi, huggingface_hub, requests, scipy.linalg
    from Foundation import NSBundle
    from livesub import app, config

    assert all(Path(p).resolve().is_relative_to(CONTENTS) for p in sys.path), sys.path
    assert Path(NSBundle.mainBundle().bundlePath()).resolve() == CONTENTS.parent
    assert Path(config.SCCAP).resolve() == CONTENTS / 'Helpers' / 'sccap', config.SCCAP
    assert os.access(config.SCCAP, os.X_OK)
    assert Path(certifi.where()).is_file()
    assert callable(app.main)
    print('OK • CPython, Cocoa, SciPy, HTTPS, bundled sccap')
    if gpu:
        import mlx.core as mx
        from mlx_audio.stt.models import qwen3_asr
        from mlx_lm.models import qwen3_5
        assert mx.sum(mx.arange(10)).item() == 45
        print('OK • MLX, Qwen3-ASR, Qwen3.5', mx.default_device())


def check_models(wav, lite=False):
    import wave
    import numpy as np
    from livesub.engines import ASR, HyTranslator, Translator
    from livesub.models import DEFAULT_ASR, LITE_MT, resolve_model

    with wave.open(wav, 'rb') as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (16000, 1, 2):
            sys.exit('Expected 16 kHz mono PCM16 WAV')
        pcm = np.frombuffer(f.readframes(15 * 16000), dtype='<i2').astype('float32') / 32768
    variant = LITE_MT if lite else '2B'
    asr, mt = resolve_model(DEFAULT_ASR), resolve_model(variant)
    if not asr or not mt:
        sys.exit(f'Missing cached ASR or {variant} model')
    source = ASR(asr)(pcm)
    if not source:
        sys.exit('No speech recognized')
    print('ASR:', source)
    result = (HyTranslator if lite else Translator)(mt)(source)
    if not result:
        sys.exit('No translation')
    print('MT:', result)


# CPython launches a semaphore tracker by invoking sys.executable -c. Here the
# executable is our app. Dispatch this one standard-library call, never eval input.
if sys.argv[-2:-1] == ['-c']:
    tracker = re.fullmatch(r'from multiprocessing\.resource_tracker import main;main\(([0-9]+)\)',
                           sys.argv[-1])
    if not tracker:
        sys.exit('Unsupported interpreter invocation')
    from multiprocessing.resource_tracker import main as track
    track(int(tracker[1]))
elif sys.argv[1:] in (['--smoke-test'], ['--check-gpu']):
    smoke_test(sys.argv[1] == '--check-gpu')
elif sys.argv[1:2] in (['--check-models'], ['--check-lite']):
    if len(sys.argv) != 3:
        sys.exit('Usage: --check-models test.wav')
    smoke_test(True)
    check_models(sys.argv[2], lite=sys.argv[1] == '--check-lite')
else:
    sys.argv[1:] = ['--menubar']
    import Quartz  # Register CGColorRef with PyObjC before creating the overlay.
    from livesub.app import main
    main()
