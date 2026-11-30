from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone
from uuid import uuid4

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
from benchmark.paths import project_path

UPSTREAM = project_path(os.environ.get('CAMROLL_SOURCE', 'external/camroll'))
COMMIT = os.environ.get('CAMROLL_REVISION', '4f7e5cf1cc597ef1f3877036724ed00a2ff9f2db')


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + uuid4().hex + '.tmp')
    with tmp.open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def verify_source():
    def git(*args):
        return subprocess.check_output(['git', '-C', str(UPSTREAM), *args], text=True).strip()
    if not UPSTREAM.is_dir():
        raise ValueError('Install the pinned CamRoll source or set CAMROLL_SOURCE')
    if git('rev-parse', 'HEAD') != COMMIT:
        raise ValueError('CamRoll HEAD differs from pinned official commit')
    files = git('ls-tree', '-r', COMMIT).splitlines()
    hashes = {}
    for entry in files:
        metadata, name = entry.split('\t', 1)
        p = UPSTREAM / name
        expected = metadata.split()[2]
        content = p.read_bytes() if p.is_file() else b''
        blob = hashlib.sha1(b'blob ' + str(len(content)).encode() + b'\0' + content).hexdigest()
        if not p.is_file() or p.is_symlink() or blob != expected:
            raise ValueError('Modified/missing official file: ' + name)
        hashes[name] = sha(p)
    extras = git('ls-files', '--others', '--exclude-standard').splitlines()
    if any(n.endswith('.py') for n in extras):
        raise ValueError('Untracked Python files in official dependency')
    return {'repository': 'https://github.com/thaoshibe/camroll', 'commit': COMMIT,
            'unmodified': True, 'files': hashes}


def bootstrap():
    for p in (ROOT, ROOT / 'benchmark', UPSTREAM / 'camroll-agent'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    if os.environ.get('CAMROLL_NO_THOUGHT_ARG', '0').lower() in {'1', 'true', 'yes', 'on'}:
        raise ValueError('CAMROLL_NO_THOUGHT_ARG must not disable the official thought schema')


def safe_id(value):
    import re
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', value) or value in {'.', '..'}:
        raise ValueError('Invalid identity')
    return value


def implementation_provenance():
    """Exact source identity for deployments without a CamAct Git checkout."""
    folders = ('benchmark/benchmark_runner', 'benchmark/services', 'benchmark/evaluator',
               'evaluation/camact_eval', 'harness/baseline', 'harness/common')
    files = [p for folder in folders for p in (ROOT / folder).rglob('*.py')]
    files.extend(HERE.glob('*.py'))
    files.extend((ROOT / 'camact_harness/__init__.py', ROOT / 'camact_harness/__main__.py'))
    return {'camact_commit': None, 'camact_commit_reason': 'deployment has no Git metadata',
            'camroll_commit': COMMIT,
            'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(files)}}
