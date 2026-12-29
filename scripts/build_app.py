"""Build LiveSubtitle.app from a synced uv-managed CPython environment on macOS."""
import argparse
import importlib.metadata as metadata
import platform
import os
import plistlib
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

SCRIPTS = Path(__file__).resolve().parent
PY = f'python{sys.version_info.major}.{sys.version_info.minor}'


def run(*args, **kwargs):
    return subprocess.run(args, check=True, **kwargs)


def bundle_packages(requirements, target):
    """Use wheel manifests and the runtime dependency graph, never copy the whole venv."""
    site = Path(sysconfig.get_path('purelib')).resolve()
    pending = list(requirements)
    seen = set()
    while pending:
        req = Requirement(pending.pop())
        if req.marker and not req.marker.evaluate():
            continue
        dist = metadata.distribution(req.name)
        name = canonicalize_name(req.name)
        if not req.specifier.contains(dist.version):
            raise RuntimeError(f'{req} expected, got {dist.version}. Run uv sync --frozen.')
        if name in seen:
            continue
        seen.add(name)
        pending.extend(dist.requires or [])
        if not dist.files:
            raise RuntimeError(f'Missing wheel manifest for {req.name}')
        for path in dist.files:
            if path.is_absolute() or set(path.parts) & {
                '..', '__pycache__', 'PyObjCTest', 'tests', 'test', '.DS_Store',
                'direct_url.json', 'sboms',
            } or path.suffix in {'.pyc', '.pth', '.safetensors'}:
                continue
            src = Path(path.locate())
            if not src.resolve().is_relative_to(site):
                raise RuntimeError(f'Non-portable dependency: {path}')
            dest = target / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
    print(f'Embedded {len(seen)} runtime distributions', flush=True)


def bundle_python(contents, source, project):
    frameworks = contents / 'Frameworks'
    lib = f'lib{PY}.dylib'
    prefix = Path(sys.base_prefix).resolve()
    shutil.copyfile(prefix / 'lib' / lib, frameworks / lib)
    run('install_name_tool', '-id', f'@rpath/{lib}', frameworks / lib)
    stdlib = contents / 'Resources' / 'runtime' / 'lib' / PY
    shutil.copytree(prefix / 'lib' / PY, stdlib, copy_function=shutil.copyfile,
                    ignore=shutil.ignore_patterns('site-packages', '__pycache__', '*.pyc',
                                                  'config-*-darwin', '_tkinter*', 'tkinter',
                                                  'idlelib', 'test', '.DS_Store'))
    # uv rewrites sysconfig at install time. Keep its metadata relocatable.
    for path in stdlib.glob('_sysconfigdata*.py'):
        data = path.read_text().replace(str(prefix), '@PYTHONHOME@')
        path.write_text(data + """
import sys
build_time_vars = {k: v.replace('@PYTHONHOME@', sys.prefix) if isinstance(v, str) else v
                   for k, v in build_time_vars.items()}
""")
    bundle_packages(project['dependencies'], stdlib / 'site-packages')
    app = contents / 'Resources' / 'app'
    for path in (source / 'livesub').rglob('*.py'):
        dest = app / path.relative_to(source)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
    shutil.copyfile(SCRIPTS / 'bundle_entry.py', app / 'bundle_entry.py')
    shutil.copyfile(source / 'LICENSE', contents / 'Resources' / 'LICENSE.txt')
    notices = contents / 'Resources' / 'ThirdParty'
    notices.mkdir()
    for name in ('README.md', 'pyobjc-core-LICENSE.txt', 'sentencepiece-LICENSE.txt',
                 'tokenizers-LICENSE.txt'):
        shutil.copyfile(source / 'third_party' / name, notices / name)
    return frameworks / lib


def minimum_os(binaries):
    # Read arm64 LC_BUILD_VERSION rather than guessing from the build host or wheel tag.
    targets = [(14, 0)]  # SCContentSharingPicker
    for i in range(0, len(binaries), 60):
        result = run('otool', '-arch', 'arm64', '-l', *binaries[i:i+60],
                     capture_output=True, text=True)
        for target in re.findall(r'\bminos\s+([0-9.]+)', result.stdout):
            targets.append(tuple(map(int, target.split('.'))))
    return '.'.join(map(str, max(targets)))


def build(app, source, identity):
    project = tomllib.loads((source / 'pyproject.toml').read_text())['project']
    contents = app / 'Contents'
    for folder in ('MacOS', 'Helpers', 'Frameworks'):
        (contents / folder).mkdir(parents=True)
    lib = bundle_python(contents, source, project)
    binaries = [*contents.rglob('*.so'), *contents.rglob('*.dylib')]
    target = minimum_os(binaries)
    print(f'Apple Silicon, macOS {target}+', flush=True)
    plist = dict(CFBundleIdentifier='app.livesubtitle.mac',
                 CFBundleName='LiveSubtitle', CFBundleDisplayName='实时字幕',
                 CFBundlePackageType='APPL', CFBundleIconFile='AppIcon', CFBundleExecutable='LiveSubtitle',
                 CFBundleVersion=project['version'], CFBundleShortVersionString=project['version'],
                 LSUIElement=True, LSMinimumSystemVersion=target,
                 NSAudioCaptureUsageDescription='采集本机播放的声音以识别语音并显示字幕。',
                 NSScreenCaptureUsageDescription='通过屏幕与系统音频录制权限获取播放声音，只处理音频。')
    (contents / 'Info.plist').write_bytes(plistlib.dumps(plist))
    for name in ('sccap', 'parakeet'):
        helper = contents / 'Helpers' / name
        run('xcrun', 'swiftc', '-O', '-parse-as-library', '-target', f'arm64-apple-macosx{target}',
            '-module-cache-path', app.parent / 'swift-cache', '-o', helper, source / (name + '.swift'))
        binaries.append(helper)
    run('xcrun', 'swift', '-module-cache-path', app.parent / 'swift-cache',
        SCRIPTS / 'Icon.swift', contents / 'Resources' / 'AppIcon.icns')
    run('xcrun', 'clang', '-O2', '-arch', 'arm64', f'-mmacosx-version-min={target}',
        '-I', sysconfig.get_path('include'), '-framework', 'Foundation',
        '-Wl,-rpath,@executable_path/../Frameworks', SCRIPTS / 'LiveSubtitle.m', lib,
        '-o', contents / 'MacOS' / 'LiveSubtitle')
    sign = ['codesign', '--force', '--sign', identity]
    if identity != '-':
        sign += ['--options', 'runtime', '--timestamp']
    for i in range(0, len(binaries), 50):
        run(*sign, *binaries[i:i+50], stderr=subprocess.PIPE)
    run(*sign, app)
    run('codesign', '--verify', '--deep', '--strict', app)
    # Use a clean HOME and a working directory unrelated to the developer checkout.
    fake_home = app.parent / 'Test Home'
    fake_home.mkdir()
    exe = contents / 'MacOS' / 'LiveSubtitle'
    env = {'HOME': str(fake_home), 'PATH': '/usr/bin:/bin:/usr/sbin:/sbin'}
    run(exe, '--smoke-test', cwd=fake_home, env=env, timeout=60)
    # A Python semaphore tracker must exit on EOF instead of starting another app.
    r, w = os.pipe()
    os.close(w)
    with os.fdopen(r, 'rb'):
        run(exe, '-B', '-S', '-I', '-c', f'from multiprocessing.resource_tracker import main;main({r})',
            cwd=fake_home, env=env, pass_fds=(r,), timeout=10)
    # Reject a launcher or dependency that still embeds the build user's home.
    paths = {bytes(p) for p in (Path.home(), source, Path(sys.prefix),
                               Path(sys.base_prefix), app.parent) if len(bytes(p)) > 1}
    for file in contents.rglob('*'):
        if file.is_file():
            data = file.read_bytes()
            if any(path in data for path in paths):
                raise RuntimeError(f'Local build path in {file.relative_to(app)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SCRIPTS.parent)
    parser.add_argument('--out', type=Path, default=Path('dist'))
    parser.add_argument('--identity', default='-', help='Developer ID Application identity (default ad hoc)')
    args = parser.parse_args()
    if sys.platform != 'darwin' or platform.machine() != 'arm64' or sys.prefix == sys.base_prefix:
        parser.error('Use a synced Apple Silicon macOS venv and uv-managed CPython.')
    dest = args.out.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / 'LiveSubtitle.app').exists() or (dest / 'LiveSubtitle.zip').exists():
        parser.error('Build already exists. Choose a new directory with --out.')
    with tempfile.TemporaryDirectory(dir=dest, prefix='打包 ') as tmp:
        app = Path(tmp) / 'LiveSubtitle.app'
        try:
            build(app, args.source.resolve(), args.identity)
        except subprocess.CalledProcessError as e:
            if e.stderr:
                print(e.stderr, file=sys.stderr)
            raise
        archive = app.with_suffix('.zip')
        run('ditto', '-c', '-k', '--norsrc', '--keepParent', app, archive)
        app.rename(dest / app.name)
        archive.rename(dest / archive.name)
    print('Created', dest / 'LiveSubtitle.app', 'and', dest / 'LiveSubtitle.zip')


if __name__ == '__main__':
    main()
