from contextlib import contextmanager
from pathlib import Path
import threading
import time
from .common import append, now, read

_local_gates={}
_gates_lock=threading.Lock()
_limit_cache={}

BASE_LIMITS = {"deepseek": 12, "embedding": 4, "qwen": 4}
MAX_LIMITS = {"deepseek": 72, "embedding": 24, "qwen": 4}


def request_limit(config, group):
    path = Path(config["archive"]) / "manifest/adaptive_concurrency_state.json"
    cached = _limit_cache.get(str(path))
    if cached and time.monotonic()-cached[0] < 1:
        return cached[1].get(group, BASE_LIMITS[group])
    try:
        limits = read(path)["request_limits"]
        value = limits[group]
        if type(value) is int and BASE_LIMITS[group] <= value <= MAX_LIMITS[group]:
            valid = {g:v for g,v in limits.items() if g in BASE_LIMITS and type(v) is int and BASE_LIMITS[g] <= v <= MAX_LIMITS[g]}
            _limit_cache[str(path)] = (time.monotonic(), valid)
            return value
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return BASE_LIMITS[group]


@contextmanager
def request_slot(config, group, audit_root):
    import fcntl
    root = Path(config["archive"]) / "manifest/request_slots" / group
    root.mkdir(parents=True, exist_ok=True)
    acquired = None
    queued = now()
    # Keep the same cross-process slots as already running builders. One
    # waiter per process opens each NFS lock file once, rather than having
    # every OpenIE thread reopen all occupied files five times per second.
    with _gates_lock:
        local_gate=_local_gates.setdefault(str(root),threading.Lock())
    with local_gate:
        candidates={}
        try:
            while acquired is None:
                limit = request_limit(config, group)
                # Legacy builders retain the same first 12/4 locks. Prefer
                # added slots so both generations can progress together.
                order = list(range(BASE_LIMITS[group], limit)) + list(range(min(BASE_LIMITS[group], limit)))
                for index in order:
                    if index not in candidates:
                        candidates[index]=(root/f"{index:03d}.lock").open("a")
                    candidate=candidates[index]
                    try:
                        fcntl.flock(candidate, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    else:
                        acquired=candidate
                        break
                if acquired is None:
                    time.sleep(0.2)
        finally:
            for candidate in candidates.values():
                if candidate is not acquired:candidate.close()
    try:
        if 'disk' in config:
            # A waiter may have queued before the disk pause and acquired its
            # slot afterwards. Recheck before logging admission or sending HTTP.
            from .resources import DiskGuard
            DiskGuard(config).wait()
        append(Path(audit_root) / "request_admission.jsonl", {"queued_at": queued,
               "admitted_at": now(), "group": group, "limit": limit, "slot": acquired.name,
               "adaptive_limit": True})
        yield
    finally:
        acquired.close()

