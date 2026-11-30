"""Locate the published dataset independently of the runtime source tree."""
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HF_REPO = "Ryanjxy/CamAct-Benchmark"
HF_REVISION = "8db6589a9cfe0cffa8473d6221fea6412091eff7"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
HF_CACHE_NAMESPACE = HF_REPO.replace("/", "--") + "-" + hashlib.sha256(HF_REPO.encode()).hexdigest()[:12]
DEFAULT_SNAPSHOT = DEFAULT_DATA_DIR / HF_CACHE_NAMESPACE / HF_REVISION / "snapshot"
_DATASET = ContextVar("camact_dataset", default=None)
RELEASE_HASHES = {
    "checksums.json": "ce43d9e67b24b996bcb8bef9249c2ca9621fd96e307d5c2119c91d0122308b49",
    "release_manifest.json": "59e26a73a4b89f7aebd242423cf2d04d7245c44c36134480fea63982d8e46549",
    "tasks.jsonl": "5e9a6cd3bb6de3606799747229aa59c8d2eb7d98a54b472c54de5c516bb96a16",
    "scoring/scoring_config.json": "2660f65f059aaafee03f9aed64dc0185ebdf8930eabc58c7c645d40b26d2f8b6",
    "scoring/adapter.py": "a33fb7e7ba9877fca56087649293d09b9eb88d8773804f1678d9e726e8066438",
    "scoring/evaluator.py": "6c9431785cfb03e1bd33d3005388adf81e4fd6ab7054d7d5a74f75e440fa92a1",
}


def project_path(value):
    return (PROJECT_ROOT / Path(value).expanduser()).resolve()


def dataset_root(value=None):
    return project_path(value or _DATASET.get() or os.environ.get("CAMACT_BENCHMARK_ROOT") or DEFAULT_SNAPSHOT)


def validate_release(value=None):
    root = dataset_root(value)
    for filename, digest in RELEASE_HASHES.items():
        path = root / filename
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Expected CamAct Hard400 revision {HF_REVISION}: invalid {path}. "
                             "Run scripts/download_benchmark.py or select a verified snapshot.")
    for directory in ("tasks", "users"):
        if not (root / directory).is_dir():
            raise ValueError(f"Missing Hard400 dataset directory: {root / directory}")
    for filename in ("scoring/adapter.py", "scoring/evaluator.py"):
        if hashlib.sha256((PROJECT_ROOT / "benchmark" / filename).read_bytes()).hexdigest() != RELEASE_HASHES[filename]:
            raise ValueError(f"Checkout scoring does not match the published release: {filename}")
    return root


@contextmanager
def use_dataset(root):
    previous = _DATASET.set(root)
    try:
        yield
    finally:
        _DATASET.reset(previous)
