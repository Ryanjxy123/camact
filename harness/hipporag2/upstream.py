"""Verify the configured, separately installed HippoRAG source."""
import subprocess

from . import OFFICIAL_COMMIT
from .common import UPSTREAM


def verify():
    if not UPSTREAM.is_dir():
        raise ValueError('Install the pinned HippoRAG source or set HIPPO_RAG_SOURCE')

    def git(*args):
        return subprocess.check_output(['git', '-C', str(UPSTREAM), *args], text=True).strip()

    if git('rev-parse', 'HEAD') != OFFICIAL_COMMIT or git('status', '--porcelain', '--untracked-files=all', '--', 'src'):
        raise ValueError('HippoRAG source differs from its configured revision')
    return {'commit': OFFICIAL_COMMIT, 'unmodified': True}
