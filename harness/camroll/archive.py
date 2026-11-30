"""Create discoverable experiment entries without rewriting raw artifacts."""
from pathlib import Path
from .common import COMMIT


def register(archive, kind):
    import fcntl
    archive = Path(archive).resolve()
    archive.mkdir(parents=True, exist_ok=True)
    entry = archive / 'README.md'
    if not entry.exists():
        entry.write_text(f'# {archive.name}\n\n'
            f'Type: {kind}. Original and final archive: `{archive}`.\n\n'
            f'CamRoll commit: `{COMMIT}`. CamAct deployment has no Git metadata.\n'
            'Canonical Benchmark, GT/rubric, Simulator, Baseline and Evaluator are unchanged.\n\n'
            'Artifacts: `manifest/` configuration and provenance; `runs/` raw executions; '
            '`evaluation/` canonical scores and costs; `memories/` frozen user memories when applicable.\n')
