#!/usr/bin/env python3
"""Build the exact image codecs for the selected upstream CLI."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
CODECS = Path(__file__).resolve().parent


def build(family):
    registry_path = ROOT / 'evaluation/camact_eval/native_codecs.json'
    registry = json.loads(registry_path.read_text())
    codec = registry['codecs'][family]

    def pinned(reference):
        path = ROOT / reference['path']
        if hashlib.sha256(path.read_bytes()).hexdigest() != reference['sha256']:
            raise RuntimeError(f'Pinned codec input differs: {reference["path"]}')
        return path

    pinned(registry['node'])
    cli = pinned(codec['cli'])
    pinned(codec['package'])
    for source in codec['sources']:
        pinned(source)
    destination = ROOT / '.tools/visual-codecs'
    destination.mkdir(parents=True, exist_ok=True)
    if family == 'claude':
        # Extract the original embedded N-API module from the pinned CLI bytes.
        with cli.open('rb') as stream:
            stream.seek(240840417)
            addon = stream.read(1471800)
        if addon[:4] != b'\x7fELF' or hashlib.sha256(addon).hexdigest() != codec['module']['sha256']:
            raise RuntimeError('Claude embedded image encoder digest mismatch')
        (ROOT / codec['module']['path']).write_bytes(addon)
        return

    rust = json.loads((CODECS.parent / 'runtimes.json').read_text())['rust']['version']
    version = subprocess.check_output(['rustc', '--version'], text=True).split()[1]
    if version != rust:
        raise RuntimeError(f'Codex image replay requires rustc {rust}')
    with tempfile.TemporaryDirectory(prefix='camact-codec-build-') as target:
        environment = dict(os.environ, CARGO_TARGET_DIR=target,
                           RUSTFLAGS=f'--remap-path-prefix={ROOT}=/camact')
        subprocess.run(['cargo', 'build', '--locked', '--release', '--manifest-path',
                        str(CODECS / 'codex/Cargo.toml')], check=True, env=environment)
        helper = ROOT / codec['helper']['path']
        shutil.copyfile(Path(target) / 'release/camact-native-codex-image-replay', helper)
        helper.chmod(0o755)
        receipt = destination / 'codex-build.json'
        receipt.write_text(json.dumps({'binary_sha256': hashlib.sha256(helper.read_bytes()).hexdigest(),
                                       'inputs': registry['codecs']['codex']['sources'],
                                       'rustc': version}, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('family', choices=('claude', 'codex'))
    build(parser.parse_args().family)
