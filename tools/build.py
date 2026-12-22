"""Build the Vista renderer library and run self-contained tests on an Apple Silicon Mac."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'renderer'
OUT = ROOT / 'build'
TESTS = ('Flight', 'Seabed', 'Shadow', 'Travel', 'Batches', 'Surface', 'Weather', 'Brush',
         'Refraction', 'Motion', 'Output')
FRAMEWORKS = ('Foundation', 'AppKit', 'Metal', 'MetalFX', 'CoreGraphics',
              'QuartzCore', 'ImageIO')


def assemble():
    """Keep the two Metal programs in dependency order. Some files are shared."""
    def parts(folder, names):
        return '\n'.join((SRC / folder / (name + '.metal')).read_text(encoding='utf-8')
                         for name in names.split())

    world = '\n'.join((
        parts('horizon', 'Terrain Eclipse Aurora Pool Weather Sky Basin Relief Rays'),
        parts('vista', 'Strata'),
        parts('horizon', 'SurfaceTrace'),
        parts('vista', 'Composite Water Vista Refraction Materials Plants Continuity Movement'),
    ))
    lighting = '\n'.join((
        '#define BL_VISTA 1',
        parts('vista', 'Composite Water'),
        parts('horizon', 'Eclipse Weather Aurora Pool'),
        parts('light', 'Light'),
        parts('vista', 'Subpixel'),
    ))
    for filename, variable, program in [('Vista.h', 'VistaShader', world),
                                        ('Shader.h', 'BLShader', lighting)]:
        text = f'static const char *{variable}={json.dumps(program)};\n'
        (OUT / filename).write_text(text, encoding='utf-8')


def run(*args):
    subprocess.run(args, cwd=ROOT, check=True)


def compile_source(source, target, flags=(), link=False):
    cpp = source.suffix == '.mm'
    args = ['xcrun', 'clang++' if cpp else 'clang', '-std=c++20' if cpp else '-std=gnu2x',
            '-arch', 'arm64', '-mmacosx-version-min=15.0', '-O2', '-fobjc-arc', '-fblocks',
            '-Wall', '-Wextra', '-Werror', '-Wno-deprecated-declarations',
            '-I', OUT, '-I', SRC / 'vista', '-I', SRC / 'light', *flags]
    if link:
        for name in FRAMEWORKS:
            args.extend(('-framework', name))
        args.append('-lz')
    else:
        args.append('-c')
    run(*args, source, '-o', target)


def library():
    light = OUT / 'Light.o'
    output = OUT / 'Output.o'
    compile_source(SRC / 'light' / 'Light.m', light,
                   ('-DBL_TEST=0', '-DBL_CAPTURE=1', '-DBL_VISTA=1', '-DBL_COMPARE_GRADE=0'))
    compile_source(SRC / 'vista' / 'Output.m', output,
                   ('-DBL_FINAL_MATERIAL=1', '-DBL_DISPLAY_STATS=1'))
    archive = OUT / 'libVista.a'
    run('xcrun', 'libtool', '-static', '-o', archive, light, output)
    print('Built', archive.relative_to(ROOT), flush=True)


def test(names):
    # Tests include the implementation where they need file-local functions.
    # Never pass through the host's recording, profiling or landscape paths.
    env = {k: v for k, v in os.environ.items() if not k.startswith('BEDROCK_')}
    env['MTL_DEBUG_LAYER'] = '1'
    for name in names:
        exe = OUT / ('Test' + name)
        source = ROOT / 'tests' / exe.name
        source = source.with_suffix('.mm' if name in ('Weather', 'Brush', 'Motion') else '.m')
        print('Testing', name, flush=True)
        compile_source(source, exe, link=True)
        subprocess.run([exe], cwd=OUT, env=env, check=True, timeout=120)
    print('Passed', len(names), 'tests')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--headers', action='store_true', help='only assemble the two shader headers')
    mode.add_argument('--test', nargs='*', choices=TESTS, metavar='NAME',
                      help='build the library, then run selected tests or the full suite')
    args = parser.parse_args()
    if not args.headers and (sys.platform != 'darwin' or platform.machine() != 'arm64'):
        parser.error('Use native arm64 Python on an Apple Silicon Mac or pass --headers')
    OUT.mkdir(exist_ok=True)
    assemble()
    if args.headers:
        return
    library()
    if args.test is not None:
        test(args.test or TESTS)


if __name__ == '__main__':
    main()
