"""Crash-safe copies around the official resume files, via the public VLM interface."""
from pathlib import Path
import shutil
from uuid import uuid4
from .common import read, write, fingerprint

FILES = ('events.json', 'images.json', 'operations.json', 'events.csv', 'images.csv')
_pause_requested = False


def request_pause(*_):
    global _pause_requested
    _pause_requested = True


def coherent(directory):
    try:
        events, images, ops = (read(Path(directory) / n) for n in FILES[:3])
        return (isinstance(events, list) and isinstance(images, list) and isinstance(ops, list)
                and len(images) == len(ops)
                and all(o['step'] == i + 1 and o['path'] == image['path']
                        and o['operation'] == image['operation'] and o.get('event') == image.get('event')
                        for i, (image, o) in enumerate(zip(images, ops))))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def save(directory):
    d = Path(directory)
    if not coherent(d):
        return
    files = {name: (d / name).read_text() for name in FILES if (d / name).is_file()}
    write(d / 'resume_checkpoint.json', {'files': files, 'sha256': fingerprint(files)})


def recover(directory):
    d = Path(directory)
    checkpoint = d / 'resume_checkpoint.json'
    present = [n for n in FILES if (d / n).exists()]
    if not checkpoint.exists():
        if coherent(d):
            return
        if present:
            raise ValueError('Partial first official checkpoint; retain run and explicitly --rebuild')
        return
    payload = read(checkpoint)
    if payload['sha256'] != fingerprint(payload['files']) or not set(payload['files']) <= set(FILES):
        raise ValueError('Resume checkpoint integrity mismatch')
    if coherent(d) and all((d / n).is_file() and (d / n).read_text() == text for n, text in payload['files'].items()):
        return
    retained = d / 'interrupted_outputs' / uuid4().hex
    retained.mkdir(parents=True)
    for name in present:
        shutil.copy2(d / name, retained / name)
    for name, content in payload['files'].items():
        tmp = d / (name + '.recover')
        tmp.write_text(content)
        tmp.replace(d / name)
    if not coherent(d):
        raise ValueError('Restored official checkpoint is invalid')


class CheckpointVLM:
    def __init__(self, inner, directory):
        self.inner, self.directory = inner, directory
        bind_directory = getattr(inner, 'bind_directory', None)
        if bind_directory is not None:
            bind_directory(directory)
        else:
            from .api_compat import DimensionSafeVLM
            self.inner = DimensionSafeVLM(inner, directory)

    def generate(self, prompt, image_paths):
        # The prior official step has completed all writes by this call boundary.
        # Never edits prompts, outputs, captions, events or retrieval behavior.
        save(self.directory)
        if _pause_requested:
            raise BuildConcurrencyPause('Scheduler requested a pause at the original checkpoint')
        try:
            return self.inner.generate(prompt, image_paths)
        except RuntimeError as exc:
            if str(exc).startswith('model_request_failed:'):
                # Stop at the original checkpoint instead of committing a skipped caption.
                raise BuildInfrastructureInterruption(str(exc)) from None
            raise


class BuildInfrastructureInterruption(BaseException):
    """External transport failure; preserve the last complete original step for resume."""


class BuildConcurrencyPause(BaseException):
    """Safe suspension requested by the external scheduler."""
