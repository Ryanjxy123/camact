from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from uuid import uuid4

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
from benchmark.paths import project_path

UPSTREAM = project_path(os.environ.get("HIPPO_RAG_SOURCE", "external/HippoRAG"))
_MEMORY_POLICY = None


def configure_process_memory():
    """Avoid synchronous huge-page compaction in this experiment's processes."""
    global _MEMORY_POLICY
    if _MEMORY_POLICY is None or _MEMORY_POLICY["pid"] != os.getpid():
        import ctypes
        result={"pid":os.getpid(),"scope":"current process and inherited children",
                "transparent_hugepages_disabled":False,"platform":sys.platform}
        if sys.platform.startswith("linux"):
            libc=ctypes.CDLL(None,use_errno=True)
            status=libc.prctl(41,ctypes.c_ulong(1),ctypes.c_ulong(0),ctypes.c_ulong(0),ctypes.c_ulong(0))
            result.update(prctl_returncode=status,errno=ctypes.get_errno() if status else 0,
                          transparent_hugepages_disabled=libc.prctl(42,0,0,0,0)==1)
        _MEMORY_POLICY=result
    return dict(_MEMORY_POLICY)


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                      ensure_ascii=False).encode()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    with temporary.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def append(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(json.dumps(value, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


@contextmanager
def lock(path, *, blocking=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        yield


def bootstrap():
    for path in (ROOT, ROOT / "benchmark", UPSTREAM / "src"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def process_identity(pid):
    try:
        # Names may contain whitespace and parentheses; fields after final ')' are stable.
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if fields[0] == "Z":
            return None
        return {"pid": int(pid), "start_ticks": int(fields[19]),
                "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip()}
    except (OSError, ValueError, IndexError):
        return None


def alive(identity):
    if not identity:
        return False
    current=process_identity(identity["pid"])
    return bool(current and current["pid"]==int(identity["pid"]) and
                current["start_ticks"]==int(identity["start_ticks"]) and current["boot_id"]==identity["boot_id"])
