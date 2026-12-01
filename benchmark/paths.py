"""Locate the published dataset independently of the runtime source tree."""
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import os
from pathlib import Path
import re

from .scoring.adapter import CONTRACT

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HF_REPO = "Ryanjxy/CamAct-Benchmark"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
CACHE_SCHEMA = "camact.benchmark-cache.v1"
COMMIT_SHA = re.compile(r"[0-9a-f]{40}")
_DATASET = ContextVar("camact_dataset", default=None)
_SCORING_INDEX = "scoring/scoring_config.json"
_RELEASE_FILES = (
    "release_manifest.json", "benchmark_manifest.json", "tasks.jsonl",
    _SCORING_INDEX, "scoring/adapter.py", "scoring/evaluator.py",
)


def project_path(value):
    return (PROJECT_ROOT / Path(value).expanduser()).resolve()


def cache_repository(cache_root: Path, repo_id: str = HF_REPO) -> Path:
    namespace = repo_id.replace("/", "--") + "-" + hashlib.sha256(repo_id.encode()).hexdigest()[:12]
    return cache_root / namespace


def dataset_revision(snapshot: Path, repo_id: str = HF_REPO) -> str | None:
    """Read the commit recorded by the downloader for a managed snapshot."""
    revision = snapshot.parent.name
    if snapshot.name != "snapshot" or not COMMIT_SHA.fullmatch(revision) or not snapshot.is_dir():
        return None
    marker = snapshot.parent / "complete.json"
    if marker.is_symlink() or snapshot.is_symlink() or snapshot.parent.is_symlink():
        return None
    try:
        state = json.loads(marker.read_bytes())
    except (OSError, ValueError):
        return None
    if (isinstance(state, dict) and state.get("schema") == CACHE_SCHEMA
            and state.get("repo_id") == repo_id and state.get("revision") == revision):
        return revision
    return None


def cached_revision(repository: Path, repo_id: str = HF_REPO) -> str | None:
    current = repository / "current.json"
    if repository.is_symlink() or current.is_symlink():
        return None
    try:
        state = json.loads(current.read_bytes())
    except FileNotFoundError:
        # Older caches have completion markers but no active snapshot pointer.
        if repository.is_dir():
            revisions = [revision for path in repository.iterdir()
                         if (revision := dataset_revision(path / "snapshot", repo_id))]
            if len(revisions) == 1:
                return revisions[0]
        return None
    except (OSError, ValueError):
        return None
    revision = state.get("revision") if isinstance(state, dict) else None
    if isinstance(revision, str) and COMMIT_SHA.fullmatch(revision):
        return dataset_revision(repository / revision / "snapshot", repo_id)
    return None


def dataset_root(value=None):
    selected = value or _DATASET.get() or os.environ.get("CAMACT_BENCHMARK_ROOT")
    if selected:
        return project_path(selected)
    repository = cache_repository(DEFAULT_DATA_DIR)
    revision = cached_revision(repository)
    return (repository / revision if revision else repository) / "snapshot"


def dataset_checksums(root: Path) -> dict:
    payload = json.loads((root / "checksums.json").read_bytes())
    if (not isinstance(payload, dict) or payload.get("algorithm") != "sha256"
            or not isinstance(payload.get("files"), dict) or not payload["files"]):
        raise ValueError(f"Invalid Benchmark checksums: {root / 'checksums.json'}")
    return payload["files"]


def validate_release(value=None, *, available_files=None):
    root = dataset_root(value)
    for directory in ("tasks", "users"):
        if not (root / directory).is_dir():
            raise ValueError(f"Missing Benchmark dataset directory: {root / directory}. "
                             "Run scripts/download_benchmark.py or select a verified snapshot.")
    checksums = dataset_checksums(root)
    if available_files is not None and checksums.keys() - available_files:
        raise ValueError("Benchmark download is missing files listed in its published checksums")
    files = {}
    for filename in _RELEASE_FILES:
        entry = checksums.get(filename)
        content = (root / filename).read_bytes()
        if (not isinstance(entry, dict) or entry.get("size") != len(content)
                or entry.get("sha256") != hashlib.sha256(content).hexdigest()):
            raise ValueError(f"Benchmark file does not match the published checksums: {root / filename}")
        files[filename] = content

    release = json.loads(files["release_manifest.json"])
    benchmark = json.loads(files["benchmark_manifest.json"])
    scoring = json.loads(files[_SCORING_INDEX])
    if not all(isinstance(document, dict) for document in (release, benchmark, scoring)):
        raise ValueError("Invalid Benchmark release metadata")
    if (release.get("schema_version") != "camact.dataset.release"
            or release.get("task_index") != "tasks.jsonl"
            or release.get("task_index_sha256") != checksums["tasks.jsonl"]["sha256"]
            or release.get("scoring_config") != _SCORING_INDEX
            or release.get("scoring_config_sha256") != checksums[_SCORING_INDEX]["sha256"]):
        raise ValueError("Benchmark release manifest does not match the task and scoring indexes")
    if (release.get("rubric_contract") != CONTRACT or benchmark.get("rubric_contract") != CONTRACT
            or scoring.get("contract") != CONTRACT):
        raise ValueError("Benchmark scoring contract is incompatible with this evaluator")

    tasks = scoring.get("tasks")
    rows = [json.loads(line) for line in files["tasks.jsonl"].splitlines() if line]
    task_ids = set()
    for row in rows:
        if (not isinstance(row, dict)
                or not all(isinstance(row.get(key), str) and row[key]
                           for key in ("task_id", "user_id", "task_folder", "task_path"))
                or row["task_path"] not in checksums or row.get("rubric_contract") != CONTRACT):
            raise ValueError("Invalid Benchmark task index entry")
        task_ids.add(row["task_id"])
    if (not task_ids or len(task_ids) != len(rows) or not isinstance(tasks, dict) or task_ids != tasks.keys()
            or any(document.get("task_count") != len(task_ids) for document in (release, benchmark, scoring))):
        raise ValueError("Benchmark task and scoring indexes do not agree")
    return root


@contextmanager
def use_dataset(root):
    previous = _DATASET.set(root)
    try:
        yield
    finally:
        _DATASET.reset(previous)
